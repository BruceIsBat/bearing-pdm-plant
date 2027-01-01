"""ISO 13374 Blocks SD, HA, PA, AG + Mock SQLite CMMS Store.

SD (State Detection)    : Hysteresis-gated NORMAL / ALERT / ALARM
HA (Health Assessment)  : Structured ISO 14224-style fault symptom tags (honest broadband scope)
PA (Prognostic Assess.) : Capped RUL point + empirical uncertainty range + explicit assumptions
AG (Advisory Generation): Deduped SQLite work orders with technician close-out feedback columns
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


SEVERITY_RANK = {"NORMAL": 0, "ALERT": 1, "ALARM": 2}


@dataclass
class DetectionResult:
    raw_state: str
    confirmed_state: str
    escalated: bool
    trigger_reasons: List[str]


class StateDetector:
    """Hysteresis state machine preventing single-spike false alarms."""

    def __init__(self, sd_cfg: Dict):
        self.escalate_n = int(sd_cfg["hysteresis_escalate_n"])
        self.clear_m = int(sd_cfg["hysteresis_clear_m"])
        self.alert_rul = float(sd_cfg["alert_rul_threshold"])
        self.alarm_rul = float(sd_cfg["alarm_rul_threshold"])
        self.alert_rms_rel = float(sd_cfg["alert_rms_rel"])
        self.alarm_rms_rel = float(sd_cfg["alarm_rms_rel"])
        self.alert_kurt_rel = float(sd_cfg["alert_kurtosis_rel"])

        self.current_state = "NORMAL"
        self.consec_alarm = 0
        self.consec_alert = 0
        self.consec_normal = 0

    def evaluate(self, rul_pred: float, rel_unclipped: Dict[str, float]) -> DetectionResult:
        reasons: List[str] = []
        rms_r = rel_unclipped["rms_rel"]
        kurt_r = rel_unclipped["kurtosis_rel"]

        is_alarm = False
        is_alert = False

        if rul_pred <= self.alarm_rul:
            is_alarm = True
            reasons.append(f"RUL<={self.alarm_rul:.2f} (pred={rul_pred:.3f})")
        elif rul_pred <= self.alert_rul:
            is_alert = True
            reasons.append(f"RUL<={self.alert_rul:.2f} (pred={rul_pred:.3f})")

        if rms_r >= self.alarm_rms_rel:
            is_alarm = True
            reasons.append(f"RMS_REL>={self.alarm_rms_rel:.2f} ({rms_r:.2f}x)")
        elif rms_r >= self.alert_rms_rel:
            is_alert = True
            reasons.append(f"RMS_REL>={self.alert_rms_rel:.2f} ({rms_r:.2f}x)")

        if kurt_r >= self.alert_kurt_rel:
            is_alert = True
            reasons.append(f"KURT_REL>={self.alert_kurt_rel:.2f} ({kurt_r:.2f}x)")

        raw_state = "ALARM" if is_alarm else ("ALERT" if is_alert else "NORMAL")

        if raw_state == "ALARM":
            self.consec_alarm += 1
            self.consec_alert += 1
            self.consec_normal = 0
        elif raw_state == "ALERT":
            self.consec_alarm = 0
            self.consec_alert += 1
            self.consec_normal = 0
        else:
            self.consec_alarm = 0
            self.consec_alert = 0
            self.consec_normal += 1

        prev = self.current_state
        if self.consec_alarm >= self.escalate_n:
            self.current_state = "ALARM"
        elif self.consec_alert >= self.escalate_n and SEVERITY_RANK[self.current_state] < 2:
            self.current_state = "ALERT"
        elif self.consec_normal >= self.clear_m:
            self.current_state = "NORMAL"

        escalated = SEVERITY_RANK[self.current_state] > SEVERITY_RANK[prev]
        return DetectionResult(
            raw_state=raw_state,
            confirmed_state=self.current_state,
            escalated=escalated,
            trigger_reasons=reasons,
        )


def assess_health(
    confirmed_state: str,
    rel_unclipped: Dict[str, float],
    quality_flags: List[str],
    sd_cfg: Dict,
) -> Dict:
    """ISO 14224-style symptom coding kept strictly within broadband feature evidence.

    Deliberately does NOT claim inner/outer/roller race diagnosis without envelope FFT fault frequencies.
    """
    rms_r = rel_unclipped["rms_rel"]
    kurt_r = rel_unclipped["kurtosis_rel"]
    cf_r = rel_unclipped["crest_factor_rel"]
    clipped = "SENSOR_CLIPPED" in quality_flags

    if confirmed_state == "NORMAL":
        return {"fault_code": "BRG-OK", "symptom": "Within commissioning baseline", "clipped": clipped}

    if rms_r >= float(sd_cfg["alarm_rms_rel"]):
        code = "BRG-WRN-SEV"
        symptom = "Sustained severe broadband vibration energy rise (wear/spalling suspect)"
    elif kurt_r >= float(sd_cfg["alert_kurtosis_rel"]) and cf_r >= 1.35:
        code = "BRG-IMP-EAR"
        symptom = "Impulsive impact spikes above baseline (early surface defect suspect)"
    elif rms_r >= float(sd_cfg["alert_rms_rel"]):
        code = "BRG-WRN-MOD"
        symptom = "Moderate broadband energy elevation (progressive wear suspect)"
    else:
        code = "BRG-TRD-DEV"
        symptom = "Model-detected degradation trend deviation from baseline"

    if clipped:
        symptom += " [WARNING: peak near sensor saturation ceiling]"
    return {"fault_code": code, "symptom": symptom, "clipped": clipped}


def generate_prognosis(
    rul_pred: float,
    half_width: float,
    rul_cap: float,
    prog_cfg: Dict,
) -> Dict:
    """ISO 13381-1-style prognostic output with explicit bounds and assumptions."""
    low = float(max(0.0, rul_pred - half_width))
    high = float(min(rul_cap, rul_pred + half_width))
    return {
        "rul_point": round(float(rul_pred), 4),
        "rul_low": round(low, 4),
        "rul_high": round(high, 4),
        "rul_cap": float(rul_cap),
        "at_healthy_cap": bool(rul_pred >= rul_cap - 0.015),
        "endpoint_definition": prog_cfg["endpoint_definition"],
        "operating_assumptions": prog_cfg["operating_assumptions"],
    }


def build_advisory(confirmed_state: str, spare_part: str) -> Dict[str, str]:
    if confirmed_state == "ALARM":
        return {
            "priority": "P1-URGENT",
            "recommended_action": (
                f"Plan immediate controlled outage inspection, pull spare {spare_part}, "
                "and verify defect with envelope FFT / visual inspection."
            ),
        }
    return {
        "priority": "P2-WATCH",
        "recommended_action": (
            f"Schedule condition verification during next maintenance window; "
            f"check spare {spare_part} stock and increase inspection cadence."
        ),
    }


class CMMSStore:
    """Lightweight SQLite telemetry log & simulated CMMS work-order register."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS predictions_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                bearing_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                cycle_idx INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                quality_flags TEXT NOT NULL,
                rms REAL,
                peak REAL,
                kurtosis REAL,
                crest_factor REAL,
                rms_rel REAL,
                kurtosis_rel REAL,
                rul_point REAL,
                rul_low REAL,
                rul_high REAL,
                raw_state TEXT,
                confirmed_state TEXT,
                fault_code TEXT,
                drift_warning INTEGER,
                latency_ms REAL
            );

            CREATE TABLE IF NOT EXISTS work_orders (
                wo_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                bearing_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                created_at_cycle INTEGER NOT NULL,
                created_at_ts TEXT NOT NULL,
                confirmed_state TEXT NOT NULL,
                priority TEXT NOT NULL,
                fault_code TEXT NOT NULL,
                symptom TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                rul_point REAL NOT NULL,
                rul_low REAL NOT NULL,
                rul_high REAL NOT NULL,
                endpoint_definition TEXT NOT NULL,
                operating_assumptions TEXT NOT NULL,
                spare_part TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                as_found_condition TEXT,
                actual_downtime_hours REAL,
                technician_notes TEXT,
                closed_at_ts TEXT,
                UNIQUE(model_name, bearing_id, confirmed_state)
            );
            """
        )
        self.conn.commit()

    def log_prediction(self, row: Dict) -> None:
        cols = list(row.keys())
        placeholders = ",".join("?" for _ in cols)
        self.conn.execute(
            f"INSERT INTO predictions_log ({','.join(cols)}) VALUES ({placeholders})",
            [row[c] for c in cols],
        )

    def open_work_order_if_new(self, wo: Dict) -> Optional[int]:
        """Idempotent per (model_name, bearing_id, confirmed_state) so alerts don't spam duplicates."""
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO work_orders (
                model_name, asset_id, bearing_id, run_id, created_at_cycle, created_at_ts,
                confirmed_state, priority, fault_code, symptom, evidence_json,
                rul_point, rul_low, rul_high, endpoint_definition, operating_assumptions,
                spare_part, recommended_action
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                wo["model_name"], wo["asset_id"], wo["bearing_id"], wo["run_id"],
                int(wo["created_at_cycle"]), str(wo["created_at_ts"]),
                wo["confirmed_state"], wo["priority"], wo["fault_code"], wo["symptom"],
                json.dumps(wo["evidence"]), float(wo["rul_point"]), float(wo["rul_low"]),
                float(wo["rul_high"]), wo["endpoint_definition"], wo["operating_assumptions"],
                wo["spare_part"], wo["recommended_action"],
            ),
        )
        self.conn.commit()
        return cur.lastrowid if cur.rowcount > 0 else None

    def close_work_order(
        self,
        wo_id: int,
        as_found_condition: str,
        actual_downtime_hours: float,
        technician_notes: str,
        closed_at_ts: str,
    ) -> None:
        self.conn.execute(
            """
            UPDATE work_orders
            SET status='CLOSED',
                as_found_condition=?,
                actual_downtime_hours=?,
                technician_notes=?,
                closed_at_ts=?
            WHERE wo_id=?
            """,
            (as_found_condition, float(actual_downtime_hours), technician_notes, closed_at_ts, int(wo_id)),
        )
        self.conn.commit()

    def clear_run(self, model_name: str, run_id: str) -> None:
        self.conn.execute("DELETE FROM predictions_log WHERE model_name=? AND run_id=?", (model_name, run_id))
        self.conn.execute("DELETE FROM work_orders WHERE model_name=? AND run_id=?", (model_name, run_id))
        self.conn.commit()

    def fetch_work_orders(self) -> List[Dict]:
        rows = self.conn.execute("SELECT * FROM work_orders ORDER BY wo_id").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()
