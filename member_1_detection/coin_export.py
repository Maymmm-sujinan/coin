"""Build CSV reports from confirmed and partial coin counts."""

import csv
from io import StringIO

from member_2_classification.coin_tally import STATUS_COMPLETE, SUPPORTED_DENOMS


def export_summary_csv(summary, *, partial_detection=False):
    """Export the tally as a Thai UTF-8 CSV with an explicit total status."""
    output = StringIO(newline="")
    report = csv.writer(output)
    report.writerow(("รายการ", "จำนวนเหรียญ", "ยอดเงิน (บาท)"))
    for value in SUPPORTED_DENOMS:
        count = summary["counts"][value]
        report.writerow((f"เหรียญ {value} บาท", count, count * value))
    report.writerow(("ยังระบุชนิดไม่ได้", summary["unassigned"], ""))
    if not summary["assigned"]:
        label, total = "ยอดเงินยังไม่ทราบ", ""
    elif summary["status"] == STATUS_COMPLETE and not partial_detection:
        label, total = "ยอดรวม", summary["total"]
    else:
        label, total = "ยอดบางส่วน", summary["total"]
    report.writerow((label, summary["assigned"], total))
    return output.getvalue().encode("utf-8-sig")
