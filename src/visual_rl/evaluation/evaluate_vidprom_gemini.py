#!/usr/bin/env python3
"""Standalone VidProM pair judge via the Google Gemini API (set GEMINI_API_KEY; use --submit to call)."""

from __future__ import annotations

import argparse
import base64
import csv
import fcntl
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from visual_rl.evaluation.vidprom_gemini_client import (
    DEFAULT_API_BASE as DEFAULT_API_BASE,
    DIMENSIONS as DIMENSIONS,
    RUBRIC as RUBRIC,
    SCHEMA as SCHEMA,
    GeminiClient as GeminiClient,
    digest as digest,
    dump as dump,
    fingerprint as fingerprint,
    load_prompts as load_prompts,
    native_video_parts as native_video_parts,
    obj as obj,
    parse_response as parse_response,
    probe as probe,
    read as read,
    read_video_visual_pair as read_video_visual_pair,
    validate as validate,
)


def run_case(
    case: dict[str, object], args: argparse.Namespace, client: GeminiClient | None
) -> tuple[dict[str, object] | None, dict[str, object]]:
    ordinal = int(case["ordinal"])
    out = args.output / "cases" / f"{ordinal:06d}"
    out.mkdir(parents=True, exist_ok=True)
    # Balance label assignment across cases, in addition to alternating left/right within cases.
    swap = (ordinal + args.seed) % 2
    sources = ["a", "b"] if not swap else ["b", "a"]
    paths = [Path(case[s]) for s in sources]
    spec: dict[str, object] = {
        "id": case["id"],
        "prompt": case["prompt"],
        "mapping": dict(zip("AB", sources)),
        "paths": [str(p.resolve()) for p in paths],
        "video_sha256": [digest(p) for p in paths],
        "model": args.model,
        "input_mode": args.input_mode,
        "frame_count": args.frame_count,
        "side": args.side,
        "seed": args.seed,
        "max_output_tokens": args.max_output_tokens,
        "api_base": args.api_base.rstrip("/"),
        "script_sha256": digest(__file__),
    }
    if (out / "manifest.json").exists() and read(out / "manifest.json") != spec:
        raise ValueError(f"{out}: inputs/settings changed; use a new output directory")
    dump(out / "manifest.json", spec)
    if (out / "result.json").exists():
        result = read(out / "result.json")
        validate(result)
        assert isinstance(result, dict)
        return result, spec
    if not (out / "request.json").exists():
        prompt_text = str(case["prompt"])
        if args.input_mode == "native-video":
            intro_end = RUBRIC.index("The target prompt")
            rubric = (
                "Compare two anonymous silent videos at native resolution and native FPS. "
                "Candidate A and Candidate B are explicitly labeled before each video. "
                "Do not call read_video_visual_pair: complete videos are attached. "
                "Use chronological evidence from the videos; cite timestamps, not image numbers.\n"
                + RUBRIC[intro_end:]
            )
            rubric = rubric.replace("sampled frames", "video frames").replace(
                "sampled sequence", "video sequence"
            )
            parts: list[dict[str, object]] = [
                {"text": rubric + "\n<TARGET_PROMPT>\n" + prompt_text + "\n</TARGET_PROMPT>"}
            ]
            parts += native_video_parts(paths, out, args)
        else:
            frames = read_video_visual_pair(
                paths,
                out / "frames",
                frameCount=args.frame_count,
                balancePositions=True,
                includeAudio=False,
                side=args.side,
                phase=ordinal % 2,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
            )
            parts = [{"text": RUBRIC + "\n<TARGET_PROMPT>\n" + prompt_text + "\n</TARGET_PROMPT>"}]
            for frame in frames:
                parts.append(
                    {
                        "text": (
                            f"Matched frame {frame['file']}; left={frame['left']}, "
                            f"right={frame['right']}; timestamps={frame['timestamps']}"
                        )
                    }
                )
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": base64.b64encode(
                                (out / "frames" / str(frame["file"])).read_bytes()
                            ).decode(),
                        }
                    }
                )
        request: dict[str, object] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": args.max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": SCHEMA,
            },
        }
        dump(out / "request.json", request)
    request = read(out / "request.json")
    assert isinstance(request, dict)
    size = len(json.dumps(request).encode())
    if size > args.max_request_mb * 1024**2:
        raise ValueError(
            f"Request {size / 1024**2:.2f} MiB exceeds configured limit; "
            "use a new output with smaller --side/--frame-count, "
            "or increase --max-request-mb if server allows"
        )
    if client is None:
        return None, spec
    if not (out / "raw-response.json").exists():
        if args.input_mode == "native-video":
            for label, path in zip("AB", paths):
                asset_file = out / f"asset-{label}.json"
                if not asset_file.exists():
                    uploaded = client.upload_video(
                        path,
                        label,
                        poll_interval=args.poll_interval,
                        timeout=args.timeout,
                    )
                    dump(asset_file, uploaded)
            contents = request["contents"]
            assert isinstance(contents, list)
            video_parts = [
                part
                for part in contents[0]["parts"]
                if isinstance(part, dict) and "fileData" in part
            ]
            for label, part in zip("AB", video_parts):
                asset = read(out / f"asset-{label}.json")
                assert isinstance(asset, dict)
                part["fileData"]["fileUri"] = asset["uri"]
            dump(out / "submitted-request.json", request)
        raw = client.generate_content(args.model, request, timeout=args.timeout)
        dump(out / "raw-response.json", raw)
    raw_saved = read(out / "raw-response.json")
    assert isinstance(raw_saved, dict)
    result = parse_response(raw_saved)
    dump(out / "result.json", result)
    return result, spec


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example: python -m visual_rl.evaluation.evaluate_vidprom_gemini "
            "--eval-a BASE --eval-b CKPT --output PAIR_EVAL\n"
            "Add --submit to call the Gemini API; set GEMINI_API_KEY in the environment. "
            "Re-running the same command resumes unfinished cases."
        ),
    )
    p.add_argument("--eval-a", type=Path, required=True, help="Directory with prompts.json and videos/")
    p.add_argument("--eval-b", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="gemini-2.5-pro")
    p.add_argument(
        "--api-base",
        default=os.environ.get("GEMINI_API_BASE", DEFAULT_API_BASE),
        help="Gemini API base URL (default: https://generativelanguage.googleapis.com)",
    )
    p.add_argument(
        "--input-mode",
        choices=["native-video", "frames"],
        default="native-video",
        help="Native silent MP4 with detected native FPS (default), or sampled frame pairs",
    )
    p.add_argument("--frame-count", type=int, default=12, help="Even matched frame pairs (default 12)")
    p.add_argument("--side", type=int, default=640, help="Max panel edge in pixels (default 640)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic A/B label-swap seed")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="First N cases for a smoke test")
    p.add_argument(
        "--video-pattern",
        default="{index:06d}-0.mp4",
        help="Filename under videos/; {index} is zero-based row index",
    )
    p.add_argument("--max-output-tokens", type=int, default=8192)
    p.add_argument("--max-request-mb", type=float, default=16)
    p.add_argument("--poll-interval", type=float, default=2)
    p.add_argument("--timeout", type=float, default=300, help="Per-request timeout in seconds")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument(
        "--submit",
        action="store_true",
        help="Submit paid API requests; default only prepares frames and request JSON",
    )
    args = p.parse_args()
    args.api_base = str(args.api_base).strip().rstrip("/")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if args.submit and not api_key:
        p.error("Set GEMINI_API_KEY; credentials are never written to output")
    if (
        args.frame_count < 2
        or args.frame_count % 2
        or min(
            args.side,
            args.workers,
            args.poll_interval,
            args.timeout,
            args.max_request_mb,
            args.max_output_tokens,
        )
        <= 0
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Need positive values and even frame-count >=2")
    a, b = load_prompts(args.eval_a), load_prompts(args.eval_b)
    if a.keys() != b.keys():
        p.error("Prompt ID sets differ; refusing implicit intersection")
    cases: list[dict[str, object]] = []
    for ordinal, key in enumerate(a):
        ia, prompt = a[key]
        ib, other = b[key]
        if prompt != other:
            p.error(f"Prompt mismatch: {key}")
        cases.append(
            {
                "ordinal": ordinal,
                "id": key,
                "prompt": prompt,
                "a": args.eval_a / "videos" / args.video_pattern.format(index=ia),
                "b": args.eval_b / "videos" / args.video_pattern.format(index=ib),
            }
        )
    if args.limit:
        cases = cases[: args.limit]
    for c in cases:
        for key in ("a", "b"):
            if not Path(c[key]).is_file():
                p.error(f"Missing video: {c[key]}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = GeminiClient(api_key, args.api_base) if args.submit else None
        rows: list[dict[str, object]] = []
        failures: list[dict[str, object]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_case, c, args, client): c for c in cases}
            for future in as_completed(futures):
                c = futures[future]
                try:
                    result, spec = future.result()
                    print(f'{c["id"]}: ' + ("scored" if result else "prepared"), flush=True)
                    if result:
                        verdict = result["verdict"]
                        mapping = spec["mapping"]
                        assert isinstance(mapping, dict)
                        row: dict[str, object] = {
                            "id": c["id"],
                            "verdict": (
                                "equivalent"
                                if verdict == "equivalent"
                                else str(mapping[str(verdict)[0]]) + "_better"
                            ),
                            "confidence": result["confidence"],
                        }
                        for label, source in mapping.items():
                            for d in DIMENSIONS:
                                row[str(source) + "_" + d] = result["candidates"][label][d]
                        rows.append(row)
                except Exception as e:
                    message = str(e)
                    if api_key:
                        message = message.replace(api_key, "[REDACTED]")
                    failures.append({"id": c["id"], "error": message})
                    print(f'{c["id"]}: ERROR {message}', flush=True)
        rows.sort(key=lambda r: str(r["id"]))
        dump(args.output / "errors.json", failures)
        summary = {
            "requested": len(cases),
            "scored": len(rows),
            "failed": len(failures),
            "mode": "submit" if args.submit else "prepare_only",
            "sources": {"a": str(args.eval_a.resolve()), "b": str(args.eval_b.resolve())},
            "verdict_counts": {
                v: sum(r["verdict"] == v for r in rows) for v in ("a_better", "equivalent", "b_better")
            },
            "mean_scores": (
                {
                    s: {d: sum(int(r[s + "_" + d]) for r in rows) / len(rows) for d in DIMENSIONS}
                    for s in ("a", "b")
                }
                if rows
                else {}
            ),
        }
        dump(args.output / "summary.json", summary)
        if rows:
            with (args.output / "scores.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
