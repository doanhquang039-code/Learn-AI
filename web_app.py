import csv
import base64
import hashlib
import hmac
import io
import json
import os
import re
import time
import zipfile
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.etree.ElementTree import ParseError

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from pydantic import BaseModel

APP_DIR    = Path(__file__).resolve().parent
OUTPUTS    = APP_DIR / "outputs"
SAMPLE_DIR = APP_DIR / "sample_data"
INDEX_PATH = APP_DIR / "index.html"

MLP_PATH     = OUTPUTS / "mlp_har.joblib"
LR_PATH      = OUTPUTS / "lr_har.joblib"
METRICS_PATH = OUTPUTS / "model_metrics.json"
XTEST_PATH   = OUTPUTS / "X_test.npz"

FEATURE_COUNT           = 561
MAX_UPLOAD_BYTES        = 10 * 1024 * 1024
MAX_ROWS                = 10_000
MAX_SENSOR_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_SENSOR_ROWS         = 100_000
SENSOR_PREVIEW_ROWS     = 8
LOW_CONF_THRESHOLD      = 0.60
STREAM_MAX_MESSAGE_BYTES = 256 * 1024
JWT_SECRET              = os.getenv("JWT_SECRET", "")
JWT_ISSUER              = "uci-har-realtime"
JWT_TTL_SECONDS         = int(os.getenv("JWT_TTL_SECONDS", "3600"))
CLASS_NAMES             = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                            "SITTING", "STANDING", "LAYING"]
SENSOR_FILE_TYPES       = {
    "accelerometer": "Accelerometer",
    "accelerometeruncalibrated": "AccelerometerUncalibrated",
    "annotation": "Annotation",
    "metadata": "Metadata",
    "orientation": "Orientation",
    "totalacceleration": "TotalAcceleration",
}

app = FastAPI(title="UCI HAR – AI Realtime Demo")


# ═══════════════════════════ helpers ════════════════════════════════════════

def _is_number(value: str) -> bool:
    try:
        float(value.strip())
        return True
    except (TypeError, ValueError):
        return False


def inspect_sensor_csv(filename: str, contents: bytes) -> Dict[str, Any]:
    if Path(filename).suffix.casefold() != ".csv":
        raise ValueError(f"{filename}: chỉ hỗ trợ tệp CSV.")

    stem = Path(filename).stem
    sensor_key = re.sub(r"[^a-z0-9]", "", stem.casefold())
    sensor_type = SENSOR_FILE_TYPES.get(sensor_key)
    if sensor_type is None:
        allowed = ", ".join(f"{name}.csv" for name in SENSOR_FILE_TYPES.values())
        raise ValueError(f"Tên tệp '{filename}' không thuộc 6 loại hỗ trợ: {allowed}.")

    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"{filename}: CSV phải mã hóa UTF-8.") from e

    if not text.strip():
        return {
            "filename": filename,
            "sensor_type": sensor_type,
            "columns": [],
            "rows": 0,
            "preview": [],
            "empty": True,
        }

    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    try:
        reader = csv.reader(io.StringIO(text), dialect)
        first_row = next(
            (row for row in reader if any(cell.strip() for cell in row)),
            None,
        )
        if first_row is None:
            return {
                "filename": filename,
                "sensor_type": sensor_type,
                "columns": [],
                "rows": 0,
                "preview": [],
                "empty": True,
            }

        first_row = [cell.strip() for cell in first_row]
        has_header = any(not _is_number(cell) for cell in first_row)
        if has_header:
            columns = [
                value or f"Cột {index}"
                for index, value in enumerate(first_row, 1)
            ]
            data_rows = reader
            first_data_row_number = 2
        else:
            columns = [f"Cột {index}" for index in range(1, len(first_row) + 1)]
            data_rows = chain([first_row], reader)
            first_data_row_number = 1

        preview = []
        row_count = 0
        for row_number, row in enumerate(data_rows, first_data_row_number):
            row = [cell.strip() for cell in row]
            if not any(row):
                continue
            if len(row) != len(columns):
                raise ValueError(
                    f"{filename}: dòng {row_number} có {len(row)} cột; "
                    f"cần {len(columns)} cột như tiêu đề."
                )
            row_count += 1
            if row_count > MAX_SENSOR_ROWS:
                raise ValueError(
                    f"{filename}: vượt quá giới hạn {MAX_SENSOR_ROWS:,} dòng."
                )
            if len(preview) < SENSOR_PREVIEW_ROWS:
                preview.append(row)
    except csv.Error as e:
        raise ValueError(f"{filename}: không đọc được cấu trúc CSV.") from e

    return {
        "filename": filename,
        "sensor_type": sensor_type,
        "columns": columns,
        "rows": row_count,
        "preview": preview,
        "empty": row_count == 0,
    }


@lru_cache(maxsize=1)
def get_model_bundles() -> Dict[str, Any]:
    bundles: Dict[str, Any] = {}
    if MLP_PATH.is_file():
        bundles["mlp"] = joblib.load(MLP_PATH)
    if LR_PATH.is_file():
        bundles["lr"] = joblib.load(LR_PATH)
    if not bundles:
        raise HTTPException(503, detail="Không tìm thấy mô hình trong outputs/")
    return bundles


def get_model_bundle() -> Dict[str, Any]:
    """Compat helper – trả về MLP bundle."""
    b = get_model_bundles()
    return b.get("mlp") or next(iter(b.values()))


@lru_cache(maxsize=1)
def load_xtest() -> Optional[Dict[str, Any]]:
    if not XTEST_PATH.is_file():
        return None
    data = np.load(str(XTEST_PATH))
    return {"X": data["X"], "y": data["y"], "s": data["s"]}


@lru_cache(maxsize=1)
def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict_bundle(bundle: Dict[str, Any], features: np.ndarray) -> List[Dict[str, Any]]:
    model       = bundle["model"]
    class_names = bundle["class_names"]
    preds       = model.predict(features)
    probas      = model.predict_proba(features)
    classes     = model.classes_

    results = []
    for i, pred in enumerate(preds):
        prob_dict = {
            class_names[int(c)]: round(float(probas[i, j]), 6)
            for j, c in enumerate(classes)
        }
        conf = round(float(probas[i].max()), 6)
        results.append({
            "row":            i + 1,
            "prediction":     class_names[int(pred)],
            "confidence":     conf,
            "low_confidence": conf < LOW_CONF_THRESHOLD,
            "probabilities":  prob_dict,
        })
    return results


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def create_access_token(subject: str, role: str, expires_in: int = JWT_TTL_SECONDS) -> str:
    """Create a compact HS256 JWT without adding a runtime dependency."""
    if not JWT_SECRET:
        raise RuntimeError("JWT_SECRET has not been configured.")
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url_encode(json.dumps({
        "sub": subject, "role": role, "iss": JWT_ISSUER,
        "iat": now, "exp": now + expires_in,
    }, separators=(",", ":")).encode())
    signed = f"{header}.{payload}".encode("ascii")
    signature = _b64url_encode(hmac.new(JWT_SECRET.encode("utf-8"), signed, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


def verify_access_token(token: str, allowed_roles: tuple[str, ...] = ("viewer", "operator", "admin")) -> Dict[str, Any]:
    """Validate an HS256 JWT and enforce the allowed application roles.

    When JWT_SECRET is absent the app deliberately runs in local-demo mode.
    Set JWT_SECRET in any shared/deployed environment to require a token.
    """
    if not JWT_SECRET:
        return {"sub": "local-demo", "role": "admin"}
    try:
        header, payload, signature = token.split(".")
        signed = f"{header}.{payload}".encode("ascii")
        expected = _b64url_encode(hmac.new(JWT_SECRET.encode("utf-8"), signed, hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            raise ValueError("signature")
        claims = json.loads(_b64url_decode(payload))
        if claims.get("iss") != JWT_ISSUER or int(claims.get("exp", 0)) < time.time():
            raise ValueError("expired or wrong issuer")
        if claims.get("role") not in allowed_roles:
            raise ValueError("role")
        return claims
    except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("JWT is invalid, expired, or lacks the required role.") from exc


def stream_features(value: Any) -> np.ndarray:
    if not isinstance(value, list) or len(value) != FEATURE_COUNT:
        raise ValueError(f"features must be an array of exactly {FEATURE_COUNT} numbers.")
    try:
        features = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("features must contain only numbers.") from exc
    if not np.isfinite(features).all():
        raise ValueError("features must not contain NaN or Infinity.")
    return features.reshape(1, FEATURE_COUNT)


def calc_metrics(true_labels: List[str], pred_labels: List[str],
                 class_names: List[str]) -> Dict[str, Any]:
    correct = sum(t == p for t, p in zip(true_labels, pred_labels))
    total   = len(true_labels)
    accuracy = round(correct / total, 4) if total else 0.0

    f1s = []
    for c in class_names:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == c and p == c)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != c and p == c)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    macro_f1 = round(float(np.mean(f1s)), 4)

    cm = []
    for tc in class_names:
        cm.append([sum(1 for t, p in zip(true_labels, pred_labels) if t == tc and p == pc)
                   for pc in class_names])

    return {"accuracy": accuracy, "macro_f1": macro_f1,
            "correct": correct, "total": total,
            "class_names": class_names, "confusion_matrix": cm}


def _normalize_label(raw: str, class_names: List[str]) -> str:
    s = raw.strip()
    if s.isdigit():
        idx = int(s)
        return class_names[idx - 1] if 1 <= idx <= len(class_names) \
               else (class_names[idx] if idx < len(class_names) else s)
    return next((c for c in class_names if c.lower() == s.lower()), s)


# ═══════════════════════════ parse uploaded data / text ═══════════════════════

def _parse_row(row: List[str], row_number: int) -> List[float]:
    if len(row) != FEATURE_COUNT:
        raise ValueError(f"Dòng {row_number} có {len(row)} cột; cần đúng {FEATURE_COUNT}.")
    vals = []
    for col, v in enumerate(row, 1):
        s = v.strip()
        if not s:
            raise ValueError(f"Dữ liệu trống ở dòng {row_number}, cột {col}.")
        try:
            n = float(s)
        except ValueError:
            raise ValueError(f"Dữ liệu không phải số ở dòng {row_number}, cột {col} ('{s}').")
        if not np.isfinite(n):
            raise ValueError(f"NaN/Inf ở dòng {row_number}, cột {col}.")
        vals.append(n)
    return vals


def parse_feature_text(text: str) -> np.ndarray:
    text = text.strip()
    if not text:
        raise ValueError("Vui lòng nhập vector đặc trưng 561 số.")
    tokens = [t.strip() for t in (text.split(",") if "," in text else text.split())]
    if tokens and tokens[-1] == "":
        tokens.pop()
    if len(tokens) != FEATURE_COUNT:
        raise ValueError(f"Vector có {len(tokens)} giá trị; yêu cầu đúng {FEATURE_COUNT} đặc trưng.")
    vals = []
    for idx, t in enumerate(tokens, 1):
        if not t:
            raise ValueError(f"Dữ liệu trống / thiếu giá trị ở vị trí đặc trưng thứ {idx}.")
        try:
            n = float(t)
        except ValueError:
            raise ValueError(f"Dữ liệu không phải số ở vị trí đặc trưng thứ {idx} (giá trị: '{t}').")
        if not np.isfinite(n):
            raise ValueError(f"NaN/Inf ở vị trí đặc trưng thứ {idx}.")
        vals.append(n)
    return np.asarray([vals], dtype=np.float64)


def parse_feature_csv(contents: bytes):
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError("CSV phải mã hóa UTF-8.") from e

    try:
        raw = [[c.strip() for c in r]
               for r in csv.reader(io.StringIO(text))
               if any(c.strip() for c in r)]
    except csv.Error as e:
        raise ValueError("Không đọc được cấu trúc CSV.") from e

    return _parse_feature_rows(raw, "CSV")


def parse_feature_xlsx(contents: bytes):
    try:
        workbook = load_workbook(io.BytesIO(contents), read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, OSError, ValueError) as e:
        raise ValueError("Tệp Excel không hợp lệ hoặc không đọc được.") from e

    try:
        if not workbook.worksheets:
            raise ValueError("Tệp Excel không có trang tính.")
        worksheet = workbook.worksheets[0]
        raw = [
            ["" if value is None else str(value).strip() for value in row]
            for row in worksheet.iter_rows(values_only=True)
            if any(value is not None and str(value).strip() for value in row)
        ]
    except (zipfile.BadZipFile, OSError, ParseError, ValueError) as e:
        raise ValueError("Tệp Excel không hợp lệ hoặc không đọc được.") from e
    finally:
        workbook.close()

    return _parse_feature_rows(raw, "Excel")


def _parse_feature_rows(raw: List[List[str]], source: str):
    if not raw:
        raise ValueError(f"{source} không có dữ liệu.")

    # Detect header
    first = raw[0]
    has_header = False
    if len(first) >= 2:
        f0_text = not _is_number(first[0])
        f1_text = not _is_number(first[1])
        rest_num = sum(1 for v in first[1:] if _is_number(v))
        if f0_text and f1_text:
            has_header = True              # e.g. "true_label","feature_0",...
        elif f0_text and rest_num >= FEATURE_COUNT:
            has_header = first[0].strip().casefold() in {
                "label", "true_label", "activity", "class", "target"
            }
        else:
            has_header = sum(1 for v in first if _is_number(v)) < len(first) // 2
    else:
        has_header = sum(1 for v in first if _is_number(v)) < len(first) // 2

    data_rows = raw[1:] if has_header else raw
    if not data_rows:
        raise ValueError(f"{source} chỉ có tiêu đề, chưa có dòng dữ liệu.")
    if len(data_rows) > MAX_ROWS:
        raise ValueError(f"Tối đa {MAX_ROWS:,} dòng mỗi lần tải lên.")

    row_len = len(data_rows[0])
    labels: Optional[List[str]] = None

    if row_len == FEATURE_COUNT + 1:
        f0_num = _is_number(data_rows[0][0])
        fl_num = _is_number(data_rows[0][-1])
        if not f0_num:
            labels    = [r[0] for r in data_rows]
            data_rows = [r[1:] for r in data_rows]
        elif not fl_num:
            labels    = [r[-1] for r in data_rows]
            data_rows = [r[:-1] for r in data_rows]
        else:
            labels    = [r[-1] for r in data_rows]
            data_rows = [r[:-1] for r in data_rows]
    elif row_len != FEATURE_COUNT:
        raise ValueError(
            f"Mỗi dòng cần {FEATURE_COUNT} đặc trưng (hoặc {FEATURE_COUNT+1} nếu kèm nhãn); "
            f"dòng đầu có {row_len} cột. Tệp cảm biến thô như TotalAcceleration.csv "
            "không thể đưa trực tiếp vào hai mô hình này; hãy dùng file mẫu 561 "
            "đặc trưng bên dưới.")

    features = [_parse_row(r, i) for i, r in enumerate(data_rows, 1)]
    return np.asarray(features, dtype=np.float64), labels


# ═══════════════════════════════ routes ══════════════════════════════════════

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_PATH)


@app.get("/outputs/{filename}", include_in_schema=False)
def serve_output(filename: str):
    p = OUTPUTS / filename
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/sample-data/{filename}", include_in_schema=False)
def serve_sample_data(filename: str):
    allowed_files = {
        "uci_har_60_rows_labeled.csv",
        "uci_har_60_rows_labeled.xlsx",
        "uci_har_120_rows_labeled.csv",
        "uci_har_120_rows_labeled.xlsx",
        "uci_har_300_rows_labeled.csv",
        "uci_har_300_rows_labeled.xlsx",
        "uci_har_600_rows_labeled.csv",
        "uci_har_600_rows_labeled.xlsx",
        "uci_har_test_samples.zip",
    }
    if filename not in allowed_files:
        raise HTTPException(404)
    path = SAMPLE_DIR / filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=filename)


@app.get("/api/health")
def health():
    b = get_model_bundles()
    return {
        "status": "ok",
        "available_models": list(b.keys()),
        "classes": CLASS_NAMES,
        "low_confidence_threshold": LOW_CONF_THRESHOLD,
        "xtest_available": XTEST_PATH.is_file(),
    }


@app.post("/api/inspect-sensor-files")
async def inspect_sensor_files(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(422, "Chọn ít nhất một tệp cảm biến CSV.")
    if len(files) > len(SENSOR_FILE_TYPES):
        raise HTTPException(422, "Mỗi lần có thể tải tối đa 6 tệp cảm biến.")

    total_bytes = 0
    seen_types = set()
    inspected_files = []
    try:
        for file in files:
            filename = file.filename or ""
            stem = Path(filename).stem
            sensor_key = re.sub(r"[^a-z0-9]", "", stem.casefold())
            if sensor_key in seen_types:
                raise HTTPException(
                    422, f"Chỉ tải một tệp cho mỗi loại cảm biến ({stem})."
                )
            seen_types.add(sensor_key)

            remaining_bytes = MAX_SENSOR_UPLOAD_BYTES - total_bytes
            contents = await file.read(remaining_bytes + 1)
            total_bytes += len(contents)
            if total_bytes > MAX_SENSOR_UPLOAD_BYTES:
                raise HTTPException(
                    413,
                    f"Tổng dung lượng các tệp vượt quá "
                    f"{MAX_SENSOR_UPLOAD_BYTES // (1024 * 1024)} MB.",
                )

            inspected_files.append(inspect_sensor_csv(filename, contents))
    except ValueError as e:
        raise HTTPException(422, detail=str(e)) from e
    finally:
        for file in files:
            await file.close()

    return {
        "files": inspected_files,
        "file_count": len(inspected_files),
        "total_rows": sum(item["rows"] for item in inspected_files),
    }


@app.get("/api/model-results")
def model_results():
    data = load_json(METRICS_PATH)
    if not data:
        raise HTTPException(404, "Chưa có outputs/model_metrics.json")
    data.setdefault("images", {
        "lr_confusion_matrix":  "/outputs/cm_LogisticRegression.png",
        "mlp_confusion_matrix": "/outputs/cm_MLP.png",
    })
    return data


@app.get("/api/generalization-evaluation")
def generalization_evaluation():
    data = load_json(OUTPUTS / "generalization_evaluation.json")
    if not data:
        raise HTTPException(
            404,
            "Chưa có đánh giá tổng quát hóa. Hãy chạy generate_analysis.py.",
        )
    return data


@app.get("/api/samples")
def get_samples():
    for p in [SAMPLE_DIR / "real_12_rows.csv", APP_DIR / "real_12_rows.csv"]:
        if p.is_file():
            break
    else:
        raise HTTPException(404, "Không tìm thấy real_12_rows.csv")

    with open(p, encoding="utf-8") as f:
        rdr = csv.reader(f)
        next(rdr)  # skip header
        samples = []
        for idx, row in enumerate(rdr, 1):
            lbl   = row[0]
            feats = [float(x) for x in row[1:]]
            samples.append({
                "id": idx, "true_label": lbl,
                "label": f"Mẫu #{idx:02d}  ({lbl})",
                "preview": [round(x, 4) for x in feats[:5]],
                "features": feats,
            })
    return {"samples": samples}


@app.get("/api/sequence")
def get_sequence():
    p = SAMPLE_DIR / "real_20_sequence.json"
    if not p.is_file():
        raise HTTPException(404, "Không tìm thấy real_20_sequence.json")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    bundles  = get_model_bundles()
    features = np.asarray([item["features"] for item in data], dtype=np.float64)
    mlp_res  = predict_bundle(bundles["mlp"], features) if "mlp" in bundles else []
    lr_res   = predict_bundle(bundles["lr"],  features) if "lr"  in bundles else []
    steps = []
    for i, item in enumerate(data):
        steps.append({
            "step": item["step"], "true_label": item["true_label"],
            "mlp": mlp_res[i] if mlp_res else None,
            "lr":  lr_res[i]  if lr_res  else None,
        })
    return {
        "disclaimer": (
            "Đây là 20 mẫu minh họa được chọn từ tập test để bao gồm đủ sáu hoạt động. "
            "Thứ tự mẫu không phải chuỗi thời gian và không phải cảm biến thời gian thực."
        ),
        "steps": steps,
    }


# ─────────────── test-row lookup (requires X_test.npz) ───────────────────────

@app.get("/api/test-row/{index}")
def test_row(index: int, model_type: str = "both"):
    if index < 0 or index > 2946:
        raise HTTPException(400, "Chỉ số phải nằm trong [0, 2946].")
    xtest = load_xtest()
    if xtest is None:
        raise HTTPException(503, "X_test.npz chưa được tạo. Hãy chạy generate_analysis.py trước.")
    bundles = get_model_bundles()
    cls     = CLASS_NAMES
    feat    = xtest["X"][index : index + 1].astype(np.float64)
    true_lbl = cls[int(xtest["y"][index])]
    subject  = int(xtest["s"][index])

    resp: Dict[str, Any] = {
        "index": index, "subject": subject, "true_label": true_lbl,
    }
    if model_type in ("mlp", "both") and "mlp" in bundles:
        resp["mlp"] = predict_bundle(bundles["mlp"], feat)[0]
    if model_type in ("lr", "both") and "lr" in bundles:
        resp["lr"] = predict_bundle(bundles["lr"], feat)[0]
    if "mlp" in resp and "lr" in resp:
        resp["agreement"] = resp["mlp"]["prediction"] == resp["lr"]["prediction"]
    return resp


# ─────────────── error analysis ──────────────────────────────────────────────

@app.get("/api/errors")
def get_errors(model: str = "mlp", page: int = 0, page_size: int = 50):
    data = load_json(OUTPUTS / "error_analysis.json")
    if not data:
        raise HTTPException(404, "Chưa có error_analysis.json. Hãy chạy generate_analysis.py.")
    key = "mlp_errors" if model == "mlp" else "lr_errors"
    errors = data.get(key, [])
    start  = page * page_size
    return {
        "model":      model,
        "total":      data.get(f"{model}_total_wrong", len(errors)),
        "page":       page,
        "page_size":  page_size,
        "errors":     errors[start : start + page_size],
        "class_names": data.get("class_names", CLASS_NAMES),
    }


# ─────────────── subject analysis ────────────────────────────────────────────

@app.get("/api/subject-analysis")
def subject_analysis():
    data = load_json(OUTPUTS / "subject_analysis.json")
    if not data:
        raise HTTPException(404, "Chưa có subject_analysis.json. Hãy chạy generate_analysis.py.")
    return data


# ─────────────── hyperparameter search ───────────────────────────────────────

@app.get("/api/hyperparams")
def hyperparams():
    data = load_json(OUTPUTS / "hyperparams.json")
    if not data:
        raise HTTPException(404, "Chưa có hyperparams.json. Hãy chạy generate_analysis.py.")
    return data


# ─────────────── ablation study ──────────────────────────────────────────────

@app.get("/api/ablation")
def ablation():
    data = load_json(OUTPUTS / "ablation.json")
    if not data:
        raise HTTPException(404, "Chưa có ablation.json. Hãy chạy generate_analysis.py.")
    return data


# ─────────────── predict-sample / predict-text / predict (batch) ─────────────

class PredictTextInput(BaseModel):
    text:        str
    model_type:  str = "both"
    true_label:  Optional[str] = None


class TokenInput(BaseModel):
    username: str
    password: str
    role: str = "operator"


@app.post("/api/auth/token")
def issue_token(payload: TokenInput):
    """Issue a development token from credentials supplied through environment variables.

    Configure API_USERNAME, API_PASSWORD, and JWT_SECRET before exposing this route.
    Roles are deliberately constrained to the three RBAC roles used by the app.
    """
    configured_user = os.getenv("API_USERNAME")
    configured_password = os.getenv("API_PASSWORD")
    if not JWT_SECRET or not configured_user or not configured_password:
        raise HTTPException(503, "JWT authentication is not configured on this server.")
    if not (hmac.compare_digest(payload.username, configured_user)
            and hmac.compare_digest(payload.password, configured_password)):
        raise HTTPException(401, "Invalid username or password.")
    if payload.role not in {"viewer", "operator", "admin"}:
        raise HTTPException(422, "role must be viewer, operator, or admin.")
    return {
        "access_token": create_access_token(payload.username, payload.role),
        "token_type": "bearer",
        "expires_in": JWT_TTL_SECONDS,
        "role": payload.role,
    }


@app.websocket("/ws/predict")
async def predict_stream(websocket: WebSocket):
    """Bidirectional realtime inference for pre-extracted UCI-HAR feature windows.

    Client message: {"features": [561 finite numbers], "model_type": "mlp"|"lr"}
    The optional query parameter `token` is required only when JWT_SECRET is set.
    """
    token = websocket.query_params.get("token", "")
    try:
        claims = verify_access_token(token, ("operator", "admin"))
    except ValueError as exc:
        await websocket.close(code=1008, reason=str(exc))
        return

    await websocket.accept()
    await websocket.send_json({
        "type": "ready", "feature_count": FEATURE_COUNT,
        "models": sorted(get_model_bundles().keys()), "role": claims["role"],
    })
    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw.encode("utf-8")) > STREAM_MAX_MESSAGE_BYTES:
                await websocket.send_json({"type": "error", "detail": "Message is too large."})
                continue
            try:
                payload = json.loads(raw)
                features = stream_features(payload.get("features"))
                model_type = str(payload.get("model_type", "mlp")).lower()
                if model_type not in {"mlp", "lr"}:
                    raise ValueError("model_type must be mlp or lr for streaming.")
                bundles = get_model_bundles()
                if model_type not in bundles:
                    raise ValueError(f"Model '{model_type}' is not available.")
                result = predict_bundle(bundles[model_type], features)[0]
                await websocket.send_json({
                    "type": "prediction", "request_id": payload.get("request_id"),
                    "model_type": model_type, "result": result,
                })
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        pass


@app.post("/api/predict-text")
def predict_text(payload: PredictTextInput):
    try:
        feat = parse_feature_text(payload.text)
    except ValueError as e:
        raise HTTPException(422, detail=str(e))
    bundles = get_model_bundles()
    mode    = payload.model_type.lower()
    resp: Dict[str, Any] = {"true_label": payload.true_label, "model_type": mode}
    if mode in ("mlp", "both") and "mlp" in bundles:
        resp["mlp"] = predict_bundle(bundles["mlp"], feat)[0]
    if mode in ("lr", "both") and "lr" in bundles:
        resp["lr"] = predict_bundle(bundles["lr"], feat)[0]
    if "mlp" in resp and "lr" in resp:
        resp["agreement"] = resp["mlp"]["prediction"] == resp["lr"]["prediction"]
    return resp


class PredictSampleInput(BaseModel):
    sample_id:  int
    model_type: str = "both"


@app.post("/api/predict-sample")
def predict_sample(payload: PredictSampleInput):
    for p in [SAMPLE_DIR / "real_12_rows.csv", APP_DIR / "real_12_rows.csv"]:
        if p.is_file():
            break
    else:
        raise HTTPException(404, "Không tìm thấy tệp mẫu.")

    target_lbl, target_feats = None, None
    with open(p, encoding="utf-8") as f:
        rdr = csv.reader(f)
        next(rdr)
        for idx, row in enumerate(rdr, 1):
            if idx == payload.sample_id:
                target_lbl   = row[0]
                target_feats = [float(x) for x in row[1:]]
                break
    if target_feats is None:
        raise HTTPException(404, f"Không tìm thấy mẫu #{payload.sample_id}")

    feat    = np.asarray([target_feats], dtype=np.float64)
    bundles = get_model_bundles()
    mode    = payload.model_type.lower()
    resp: Dict[str, Any] = {
        "sample_id": payload.sample_id,
        "true_label": target_lbl, "model_type": mode,
    }
    if mode in ("mlp", "both") and "mlp" in bundles:
        resp["mlp"] = predict_bundle(bundles["mlp"], feat)[0]
    if mode in ("lr", "both") and "lr" in bundles:
        resp["lr"]  = predict_bundle(bundles["lr"],  feat)[0]
    if "mlp" in resp and "lr" in resp:
        resp["agreement"] = resp["mlp"]["prediction"] == resp["lr"]["prediction"]
    return resp


@app.post("/api/predict")
async def predict_csv(
    file:        UploadFile = File(...),
    labels_file: Optional[UploadFile] = File(None),
    model_type:  str = Form("mlp"),
):
    suffix = Path(file.filename).suffix.casefold() if file.filename else ""
    if suffix not in (".csv", ".xlsx"):
        raise HTTPException(400, "Vui lòng tải lên tệp .csv hoặc .xlsx.")

    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Tệp vượt quá {MAX_UPLOAD_BYTES//(1024*1024)} MB.")
        parser = parse_feature_xlsx if suffix == ".xlsx" else parse_feature_csv
        features, extracted_labels = parser(contents)
    except ValueError as e:
        raise HTTPException(422, detail=str(e))
    finally:
        await file.close()

    true_labels = extracted_labels
    if labels_file and labels_file.filename:
        try:
            lc = await labels_file.read(MAX_UPLOAD_BYTES + 1)
            ltext  = lc.decode("utf-8-sig")
            sep_lb = [ln.strip() for ln in ltext.splitlines() if ln.strip()]
            if len(sep_lb) == len(features):
                true_labels = sep_lb
            elif len(sep_lb) == len(features) + 1:
                true_labels = sep_lb[1:]
            else:
                raise HTTPException(422,
                    f"Số nhãn ({len(sep_lb)}) ≠ số dòng đặc trưng ({len(features)}).")
        except UnicodeDecodeError:
            raise HTTPException(422, "Tệp nhãn phải mã hóa UTF-8.")
        finally:
            await labels_file.close()

    bundles  = get_model_bundles()
    cls      = CLASS_NAMES
    mode     = model_type.lower()

    mlp_res = predict_bundle(bundles["mlp"], features) if mode in ("mlp", "both") and "mlp" in bundles else None
    lr_res  = predict_bundle(bundles["lr"],  features) if mode in ("lr",  "both") and "lr"  in bundles else None

    true_norm = None
    if true_labels:
        true_norm = [_normalize_label(l, cls) for l in true_labels]

    results = []
    for i in range(len(features)):
        item: Dict[str, Any] = {"row": i + 1}
        if true_norm:
            item["true_label"] = true_norm[i]
        if mode == "both":
            item["mlp"] = mlp_res[i]
            item["lr"]  = lr_res[i]
            item["agreement"] = mlp_res[i]["prediction"] == lr_res[i]["prediction"]
        elif mode == "lr":
            item.update({k: lr_res[i][k] for k in ("prediction","confidence","low_confidence","probabilities")})
        else:
            item.update({k: mlp_res[i][k] for k in ("prediction","confidence","low_confidence","probabilities")})
        results.append(item)

    resp: Dict[str, Any] = {
        "model_type": mode, "rows": len(results),
        "has_ground_truth": true_norm is not None,
        "results": results,
    }
    if true_norm:
        if mlp_res:
            resp["mlp_metrics"] = calc_metrics(true_norm, [r["prediction"] for r in mlp_res], cls)
        if lr_res:
            resp["lr_metrics"]  = calc_metrics(true_norm, [r["prediction"] for r in lr_res],  cls)
    return resp
