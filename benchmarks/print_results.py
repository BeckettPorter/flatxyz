"""Reprints the archived v0.3.20 benchmark tables offline (Python 3.11+ standard library only).

Note: This script formats the stored JSON results in benchmarks/results/ (the standalone
exact polygon-clipping evaluator used to generate those JSONs is not bundled in this package).

Usage:
    python benchmarks/print_results.py               main archived tables
    python benchmarks/print_results.py blind         12 held-out blind ATLAS-15k segments
    python benchmarks/print_results.py dev           12 original benchmark segments + PHerc1667 w036
    python benchmarks/print_results.py flatboi       head-to-head vs upstream flatboi
    python benchmarks/print_results.py letters       PHerc0846B letters orientation & ink test
    python benchmarks/print_results.py segments      34 published stretched segments
    python benchmarks/print_results.py vc3d          official Windows VC3D checks
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def load(name: str):
    return json.loads((R / name).read_text(encoding="utf-8"))


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def _print_atlas_group(title: str, rows: list, summary: dict | None = None, exceptions: list | None = None):
    print(f"## {title}\n")
    out_rows = []
    for r in rows:
        f = r["v0320_full"]
        a = r["arms_clip_red_pct"]
        ps = r["paired_vs_v0319_shipped"]
        pn = r["paired_vs_v0319_noalign"]
        gain_w10 = ps.get("w10_gain_new")
        gain_str = f"{100*gain_w10:.1f}%" if gain_w10 is not None else "n/a"
        out_rows.append((
            r["seg_id"],
            f"{f['clip_before']:.4f}",
            f"{f['clip_after']:.4f}",
            f"{a['v0319_shipped']:+.1f}%",
            f"{a['v0320_opt_only']:+.1f}%",
            f"{f['clip_red_pct']:+.2f}%",
            f"{f['nearest_red_pct']:+.2f}%",
            f"{ps['full_joint_ratio']:.3f} ({ps['opt_only_joint_ratio']:.3f})",
            f"{ps['same_mask_trim1_ratio']:.3f}x",
            f"{f['cov_pct']:.2f}% ({ps['lost_pp']:.2f}/{pn['lost_pp']:.2f} pp; guard {r['chord_guard_deleted_pp']:.2f} pp)",
            f"{ps['drops_charged_red_pct']:+.1f}%",
            f"{100*r['v0319_shipped_within_10pct']:.2f}%->{100*f['within_10pct']:.2f}% (shared {100*ps['delta_w10_joint']:+.2f} pp, new {gain_str})",
            f"{f['max_e']:.2f}",
            f"{r['win_wall_s_med']:.2f} s / {r['linux_ext4_wall_s_med']:.2f} s",
        ))
    table(
        (
            "Segment",
            "Input E_SD",
            "v0.3.20 E_SD",
            "v0.3.19 red.",
            "No-guard red.",
            "v0.3.20 red. (clip)",
            "v0.3.20 red. (nearest)",
            "Shared excess ratio vs v0.3.19 (no guard)",
            "Same-mask 1% trim vs v0.3.19",
            "Kept area (lost vs v0.3.19/noalign; guard)",
            "Drops-charged",
            "Step share within 10%",
            "Max E",
            "Win / Linux wall",
        ),
        out_rows,
    )
    if summary is not None:
        a = summary["arms"]
        viols = summary["total_integrity_violations"]
        exc_note = f", {len(exceptions)} net-coverage exception" if exceptions else ""
        tr = summary["same_mask_trim1_ratio_vs_shipped_min_med_max"]
        print(
            f"Summary ({len(rows)} segments, {viols} geometry/integrity violations{exc_note}): "
            f"v0.3.20 default (with E~5 chord guard) improved {a['v0320_full']['improved_count']}/{len(rows)} "
            f"[clip med {a['v0320_full']['clip_med_pct']:+.2f}%, range {a['v0320_full']['clip_range_pct'][0]:+.2f}% to {a['v0320_full']['clip_range_pct'][1]:+.2f}%; "
            f"nearest med {a['v0320_full']['nearest_med_pct']:+.2f}%, {a['v0320_full']['nearest_range_pct'][0]:+.2f}% to {a['v0320_full']['nearest_range_pct'][1]:+.2f}%], "
            f"shared excess ratio med {summary['full_joint_ratio_vs_shipped_med']:.4f} "
            f"(no guard: {a['v0320_opt_only']['improved_count']}/{len(rows)}, med {a['v0320_opt_only']['clip_med_pct']:+.2f}%, shared ratio med {summary['opt_only_joint_ratio_vs_shipped_med']:.4f}; "
            f"v0.3.19: {a['v0319_shipped']['improved_count']}/{len(rows)}, med {a['v0319_shipped']['clip_med_pct']:+.2f}%), "
            f"same-mask 1% trim vs v0.3.19 med {tr[1]:.3f}x [{tr[0]:.3f}x-{tr[2]:.3f}x, >1.05 on {summary['same_mask_trim1_gt_105_count']}/{len(rows)}], "
            f"lost {summary['lost_pp_vs_shipped_range'][0]:.2f}-{summary['lost_pp_vs_shipped_range'][1]:.2f} pp vs v0.3.19 "
            f"(chord guard dropped {summary['chord_guard_deleted_pp_range'][0]:.2f}-{summary['chord_guard_deleted_pp_range'][1]:.2f} pp; "
            f"drops-charged all-{len(rows)} med {summary['drops_charged_all12_med_pct']:+.2f}%).\n"
        )


def blind():
    doc = load("heldout_12_v0320.json")
    _print_atlas_group(doc["dataset"], doc["rows"], doc["summary"], doc.get("net_coverage_exceptions"))


def dev():
    doc = load("original_12_v0320.json")
    _print_atlas_group("12 Original ATLAS-15k Benchmark Segments (originally blind in v0.3.1; inspected during v0.3.20 diagnosis)", doc["original_rows"], doc["summary_original_12"])
    _print_atlas_group("Published Million-Quad Segment (PHerc1667 w036)", [doc["pherc1667_w036"]], None)


def flatboi():
    doc = load("flatboi_comparison_v0320.json")
    print("## Head-to-Head vs Upstream flatboi (4 cores, shared papyrus area)\n")
    for budget, label in (("flatboi_50", "50 iterations (flatboi default)"), ("flatboi_20", "20 iterations (matched cap)")):
        rows = []
        for r in doc["rows"]:
            c = r["comparisons"][budget]
            fx_l = r["flatxyz_linux"]
            fx_w = r["flatxyz_win"]
            seg = r["key"].split("__")[1]
            if seg == "20260119120000":
                seg = "PHerc1667 w036"
            rows.append((
                seg,
                f"{c['continuous_common_b']:.4f}",
                f"{c['continuous_common_a']:.4f}",
                f"{c['continuous_excess_ratio']:.3f}x ({c['agreed_label']})",
                f"{c['continuous_same_mask_trim1_ratio']:.3f}x ({c['same_mask_trim1_label']})",
                f"{100*c['cov_flatboi_nr']:.2f}% / {100*c['cov_flatxyz_nr']:.2f}% (clip {100*c['cov_flatxyz_continuous']:.2f}%)",
                f"{c['flatboi_wall_s_med']:.2f} s [{c['flatboi_wall_s_range'][0]:.2f}-{c['flatboi_wall_s_range'][1]:.2f}]",
                f"{fx_l['wall_s_med']:.2f} s [{fx_l['wall_s_range'][0]:.2f}-{fx_l['wall_s_range'][1]:.2f}] ({c['speedup_matched_linux']:.1f}x) / Win {fx_w['wall_s_med']:.2f} s [{fx_w['wall_s_range'][0]:.2f}-{fx_w['wall_s_range'][1]:.2f}]",
                f"{c['flatboi_peak_rss_mib_max']:.0f} vs {fx_l['peak_rss_mib_max']:.0f} MiB ({c['rss_ratio_matched_linux']:.1f}x)",
            ))
        print(f"### vs flatboi ({label})\n")
        table(
            ("Segment", "flatboi E_SD", "flatxyz E_SD", "Shared excess ratio", "Same-mask 1% trim", "Kept area nearest: flatboi / flatxyz", "flatboi Linux wall [range]", "flatxyz Linux / Win wall [range]", "Peak RSS (Linux)"),
            rows,
        )


def letters():
    doc = load("letters_pherc0846b_v0320.json")
    print("## PHerc0846B Letters Orientation & Ink Test (reader-v3 CPU, 3-window means, synthetic unevenness)\n")
    m = doc["means"]
    rows = [
        ("Published reference", f"{m['R'][0]:.4f}", f"{m['R'][1]:.4f}", "n/a", "0.00 deg", "Reference (>=0.95 check)"),
        ("Published reference rotated 180 deg", f"{m['R_rot180'][0]:.4f}", f"{m['R_rot180'][1]:.4f}", "180.00 deg", "180.00 deg", f"Fine delta {doc['rot180_control_R_delta'][1]:+.4f}"),
    ]
    for g in ("G0", "G1", "G2"):
        oc = doc["orientation_checks"][g]
        g_label = f"Grid {g[1]}"
        for suf, desc, forced, meas in (
            ("U", "Uneven input", "n/a", f"{oc['row_dir_deg']['U']:+.2f} deg"),
            ("B", "flatboi (50 iters)", "n/a", f"{oc['row_dir_deg']['B']:+.2f} deg"),
            ("X19", "flatxyz v0.3.19 default", f"{oc['v0319_default_rot_deg']:+.2f} deg", f"{oc['row_dir_deg']['X19']:+.2f} deg"),
            ("N19", "flatxyz v0.3.19 --no-align-z", "0.00 deg", f"{oc['row_dir_deg']['N19']:+.2f} deg"),
            ("N19_rot180", "v0.3.19 --no-align-z rotated 180 deg", "180.00 deg", f"{oc['row_dir_deg']['N19_rot180']:+.2f} deg"),
            ("V20", "flatxyz v0.3.20 default", f"{oc['v0320_default_rot_deg']:.2f} deg", f"{oc['row_dir_deg']['V20']:+.2f} deg"),
        ):
            k = f"{g}{suf}"
            rows.append((f"{g_label} -- {desc}", f"{m[k][0]:.4f}", f"{m[k][1]:.4f}", forced, meas, ""))
    table(("Case", "Full mean", "Fine mean", "Forced rotation", "Measured row angle", "Notes"), rows)
    print(
        f"Outcome: strokes recovered={doc['strokes_back']} "
        f"(v0.3.20 - uneven full={doc['v20_minus_u_full']}, fine={doc['v20_minus_u_fine']}), "
        f"vs flatboi={doc['against_flatboi'].lower()} (fine={doc['v20_minus_flatboi_fine']}), "
        f"v0.3.20 - v0.3.19 default fine={doc['v20_minus_v19_default_fine']}.\n"
    )


def segments():
    doc = load("stretched_34_v0320.json")
    print("## 34 Published Stretched Segments (share of grid steps within 10% of true length; single-run wall times)\n")
    rows = []
    for r in doc["rows"]:
        rows.append((
            r["key"].replace("_", " ", 1),
            f"{r['area_cm2']:.1f}",
            f"{r['before_whole']:.3f}->{r['after_whole']:.3f}",
            f"{r['before_same_area']:.3f}->{r['after_same_area']:.3f}",
            r["result"],
            f"{r['cont_2279_before']:.3f}->{r['cont_2279_after']:.3f} ({r['cont_2279_result']})",
            f"{100*r['kept']:.1f}%",
            f"{100*r['vc_check_scale_max_dev']:.2f}%",
            f"{r['wall_s']:.2f} s",
        ))
    table(
        ("Segment", "cm2", "Whole grid", "Same area (within 10%)", "Outcome", "Continuous #2279", "Area kept", "checkScale", "Wall"),
        rows,
    )
    c = doc["counts"]
    c2279 = doc["counts_continuous_2279"]
    print(
        f"Summary: {c['better']} better / {c['level']} level / {c['worse']} worse / {c['failed']} failed "
        f"(continuous #2279: {c2279['better']}/{c2279['level']}/{c2279['worse']}/{c2279['failed']}). "
        f"Median same-area {doc['median_before_same_area']:.4f} -> {doc['median_after_same_area']:.4f}, "
        f"geometry violations={doc['geometry_violations_count']}, max checkScale={100*doc['vcr_max_abs_dev_34']:.2f}%, "
        f"max #2279 diff={doc['iso2279_max_diff_34']:.2e}.\n"
    )


def vc3d():
    doc = load("vc3d_windows_v0320.json")
    print(f"## Official Windows VC3D Checks ({doc['vc3d_release_asset']}, {doc['distinct_surfaces_checked']} distinct surfaces / {doc['total_conversions']} conversions)\n")
    rows = [
        (r["name"], str(r["rc"]), f"{r['obj_verts']:,d}", f"{r['obj_faces']:,d}", f"{r['wall_s']:.2f} s")
        for r in doc["vc_tifxyz2obj_checks"]
    ]
    table(("Surface (v0.3.20 output)", "Exit code", "OBJ vertices", "OBJ faces", "Wall (single run)"), rows)
    g = doc["vc3d_gui_check"]
    print(
        f"Live VC3D.exe GUI: imported PHerc0175B-x02482 via UUID namespace (ingested={g['imported_via_uuid_namespace']['ingested']}, "
        f"problems={g['imported_via_uuid_namespace']['problems']}) and bundled_example via --uuid "
        f"(ingested={g['imported_via_flatxyz_uuid_flag']['ingested']}, problems={g['imported_via_flatxyz_uuid_flag']['problems']}); "
        f"screenshot {g['screenshot_file']}.\n"
    )


if __name__ == "__main__":
    valid = {"blind", "dev", "flatboi", "letters", "segments", "vc3d"}
    want = sys.argv[1:] or ["blind", "dev", "flatboi", "letters", "segments", "vc3d"]
    if set(want) - valid:
        sys.exit(__doc__)
    for w in want:
        globals()[w]()
