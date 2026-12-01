import argparse
import csv
import io
import json
import math
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from agent_copy_benchmarked import (
    RESEARCH_SKILL,
    extract_webpage,
    is_research_request,
    web_search,
)

METRICS = ("CPU (%)", "GPU 0 (%)", "RAM (GiB)", "VRAM 0 (GiB)")
MODEL_NAME = "qwen/qwen3.5-9b"
# nvidia-smi can take several seconds to answer while the GPU is saturated by inference
NVIDIA_SMI_TIMEOUT = 15


class ResourceMonitor:
    def __init__(self):
        self.samples = []
        self.errors = set()
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        values = dict.fromkeys(METRICS)
        try:
            values["CPU (%)"] = psutil.cpu_percent(interval=None)
        except (OSError, psutil.Error) as exc:
            self.errors.add(f"CPU monitoring: {exc}")
        try:
            values["RAM (GiB)"] = psutil.virtual_memory().used / 1024**3
        except (OSError, psutil.Error) as exc:
            self.errors.add(f"RAM monitoring: {exc}")
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=NVIDIA_SMI_TIMEOUT,
            )
            row = next(csv.reader(io.StringIO(result.stdout)))
            if len(row) != 2:
                raise ValueError("unexpected nvidia-smi output")
            for metric, raw, divisor in (
                ("GPU 0 (%)", row[0], 1),
                ("VRAM 0 (GiB)", row[1], 1024),
            ):
                try:
                    value = float(raw.strip()) / divisor
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("invalid numeric value")
                    values[metric] = value
                except ValueError:
                    self.errors.add(f"{metric}: unavailable from nvidia-smi")
        except (
            OSError,
            subprocess.SubprocessError,
            csv.Error,
            ValueError,
            StopIteration,
        ) as exc:
            self.errors.add(f"GPU monitoring: {exc}")
        return values

    def start(self):
        self.samples.append(self.sample())

        def monitor():
            try:
                psutil.cpu_percent(interval=None)
            except (OSError, psutil.Error) as exc:
                self.errors.add(f"CPU monitoring: {exc}")
            deadline = time.perf_counter() + 1
            while not self.stop_event.wait(max(0, deadline - time.perf_counter())):
                self.samples.append(self.sample())
                deadline = max(deadline + 1, time.perf_counter())

        self.thread = threading.Thread(target=monitor, daemon=True)
        try:
            self.thread.start()
        except RuntimeError as exc:
            self.errors.add(f"Periodic monitoring could not start: {exc}")
            self.thread = None

    def stop(self):
        self.stop_event.set()
        final = self.sample()
        if self.thread is not None:
            self.thread.join()
        self.samples.append(final)

    def display(self, duration):
        def format_value(value):
            return f"{value:.2f}" if value is not None else "N/A"

        print("\n--- Benchmark: system-wide usage, NVIDIA GPU 0 ---")
        print(f"{'Metric':<18} {'Initial':>10} {'Peak':>10} {'Final':>10}")
        for metric in METRICS:
            available = [
                sample[metric] for sample in self.samples if sample[metric] is not None
            ]
            peak = max(available) if available else None
            print(
                f"{metric:<18} {format_value(self.samples[0][metric]):>10} "
                f"{format_value(peak):>10} {format_value(self.samples[-1][metric]):>10}"
            )
        print(f"Execution time: {duration:.2f} seconds")
        for error in sorted(self.errors):
            print(f"Monitoring warning: {error}")


class ModelMetrics(BaseCallbackHandler):
    """Collect per-call metadata without changing model responses."""

    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def on_llm_end(self, response, **kwargs):
        output = response.llm_output or {}
        generation = (
            response.generations[0][0]
            if response.generations and response.generations[0]
            else None
        )
        message = getattr(generation, "message", None)
        metadata = getattr(message, "response_metadata", {}) or {}
        usage = (
            getattr(message, "usage_metadata", None)
            or output.get("token_usage")
            or metadata.get("token_usage")
            or {}
        )
        stats = metadata.get("stats") or output.get("stats") or {}
        with self.lock:
            self.calls.append(
                {
                    "input_tokens": usage.get(
                        "input_tokens", usage.get("prompt_tokens")
                    ),
                    "output_tokens": usage.get(
                        "output_tokens", usage.get("completion_tokens")
                    ),
                    "total_tokens": usage.get("total_tokens"),
                    "prompt_speed": stats.get(
                        "prompt_tokens_per_second",
                        metadata.get("prompt_tokens_per_second"),
                    ),
                    "generation_speed": stats.get(
                        "tokens_per_second", metadata.get("tokens_per_second")
                    ),
                }
            )

    def display(self):
        print("\n--- Model metadata (classifier and agent calls) ---")
        if not self.calls:
            print("No model response metadata available.")
            return
        print(
            f"{'Call':<6} {'Input tokens':>13} {'Output tokens':>14} "
            f"{'Total tokens':>13} {'Prompt tok/s':>14} {'Gen tok/s':>12}"
        )
        for index, call in enumerate(self.calls, 1):

            def format_value(value):
                if isinstance(value, float):
                    return f"{value:.2f}"
                return str(value) if value is not None else "N/A"

            print(
                f"{index:<6} {format_value(call['input_tokens']):>13} "
                f"{format_value(call['output_tokens']):>14} "
                f"{format_value(call['total_tokens']):>13} "
                f"{format_value(call['prompt_speed']):>14} "
                f"{format_value(call['generation_speed']):>12}"
            )
        print("N/A means the API metadata did not expose the metric.")


class LMStudioLogs:
    """Keep two log streams alive and retain only per-request timing metadata."""

    def __init__(self):
        self.processes = []
        self.threads = []
        self.events = []
        self.warnings = set()
        self.lock = threading.Lock()
        self.start_ms = None

    def start(self):
        executable = shutil.which("lms")
        if not executable:
            self.warnings.add("LM Studio CLI 'lms' was not found on PATH.")
            return
        for source, options in (
            ("model", ["--filter", "input,output", "--stats"]),
            ("server", []),
        ):
            try:
                process = subprocess.Popen(
                    [
                        executable,
                        "log",
                        "stream",
                        "--source",
                        source,
                        *options,
                        "--json",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except OSError as exc:
                self.warnings.add(f"Could not start {source} log stream: {exc}")
                continue
            thread = threading.Thread(
                target=self._read, args=(source, process), daemon=True
            )
            try:
                thread.start()
            except RuntimeError as exc:
                self.warnings.add(f"Could not read {source} log stream: {exc}")
                try:
                    process.terminate()
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                        process.wait(timeout=2)
                    except (OSError, subprocess.SubprocessError) as stop_exc:
                        self.warnings.add(
                            f"Could not stop {source} log stream: {stop_exc}"
                        )
                except (OSError, subprocess.SubprocessError) as stop_exc:
                    self.warnings.add(f"Could not stop {source} log stream: {stop_exc}")
                continue
            self.processes.append((source, process))
            self.threads.append(thread)

    def _read(self, source, process):
        for line in process.stdout:
            try:
                event = json.loads(line)
                data = event["data"]
                timestamp = event["timestamp"]
                if not isinstance(data, dict) or not isinstance(
                    timestamp, (int, float)
                ):
                    raise ValueError("unexpected event structure")
                if source == "model":
                    if data.get("modelIdentifier") != MODEL_NAME:
                        continue
                    kind = data.get("type")
                    if kind not in {"llm.prediction.input", "llm.prediction.output"}:
                        continue
                    stats = data.get("stats")
                    record = {
                        "type": kind,
                        "stats": stats if isinstance(stats, dict) else {},
                    }
                else:
                    if data.get("type") != "server.log":
                        continue
                    content = data.get("content")
                    if not isinstance(content, str):
                        raise ValueError("unexpected server log content")
                    timings = []
                    for match in re.finditer(
                        r"(?<!\w)(prompt eval time|eval time)\s*=\s*"
                        r"([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*"
                        r"\([^)]*?([\d.]+)\s*tokens per second\)",
                        content,
                        re.IGNORECASE,
                    ):
                        timings.append(
                            (
                                match.group(1).lower(),
                                float(match.group(2)) / 1000,
                                float(match.group(4)),
                            )
                        )
                    record = {
                        "type": "server.log",
                        "timings": timings,
                        "chat_request": (
                            "/v1/chat/completions" in content
                            and bool(re.search(r"\bPOST\b", content, re.IGNORECASE))
                            and bool(re.search(r"\brequest\b", content, re.IGNORECASE))
                        ),
                    }
                with self.lock:
                    if self.start_ms is not None and timestamp >= self.start_ms:
                        self.events.append((timestamp, source, record))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                with self.lock:
                    self.warnings.add(f"Could not parse an {source} log event.")

    def begin(self):
        with self.lock:
            self.events = []
            self.start_ms = time.time() * 1000

    def finish(self, end_ms):
        # Allow asynchronous log messages from the completed response to arrive.
        time.sleep(0.5)
        with self.lock:
            events = [event for event in self.events if event[0] <= end_ms + 500]
            self.start_ms = None
            self.events = []
            warnings = set(self.warnings)
        for source, process in self.processes:
            if process.poll() is not None:
                warnings.add(f"The {source} log stream stopped unexpectedly.")
        return events, warnings

    def close(self):
        for _, process in self.processes:
            if process.poll() is None:
                try:
                    process.terminate()
                except OSError as exc:
                    self.warnings.add(
                        f"Could not terminate LM Studio log stream: {exc}"
                    )
        for _, process in self.processes:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                    process.wait(timeout=2)
                except (OSError, subprocess.SubprocessError) as exc:
                    self.warnings.add(f"Could not stop LM Studio log stream: {exc}")
        for thread in self.threads:
            thread.join(timeout=2)


def inference_summary(calls, events):
    """Summarize callbacks and time-window-correlated LM Studio events."""
    outputs = [
        event["stats"]
        for _, source, event in events
        if source == "model" and event["type"] == "llm.prediction.output"
    ]
    inputs = sum(
        1
        for _, source, event in events
        if source == "model" and event["type"] == "llm.prediction.input"
    )
    server_events = [event for _, source, event in events if source == "server"]
    request_events = sum(1 for event in server_events if event.get("chat_request"))
    timings = [timing for event in server_events for timing in event["timings"]]
    warnings = []
    summary = {}
    expected = len(calls) or len(outputs)

    def number(value):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(value) and value >= 0:
                return value
        return None

    for metric, log_key in (
        ("input_tokens", "promptTokensCount"),
        ("output_tokens", "predictedTokensCount"),
        ("total_tokens", "totalTokensCount"),
    ):
        callback_values = [number(call.get(metric)) for call in calls]
        log_values = [number(stats.get(log_key)) for stats in outputs]
        if calls and all(value is not None for value in callback_values):
            summary[metric] = sum(callback_values)
            summary[f"{metric}_source"] = "LangChain callbacks"
        elif (
            expected
            and len(outputs) == expected
            and all(value is not None for value in log_values)
        ):
            summary[metric] = sum(log_values)
            summary[f"{metric}_source"] = "LM Studio model logs (window)"
        else:
            summary[metric] = None
            summary[f"{metric}_source"] = "unavailable"
            warnings.append(f"{metric} unavailable or incomplete.")

    for name, kind in (("prompt", "prompt eval time"), ("generation", "eval time")):
        matched = [
            (seconds, speed) for label, seconds, speed in timings if label == kind
        ]
        if expected and len(matched) == expected:
            summary[f"{name}_time_s"] = sum(seconds for seconds, _ in matched)
            summary[f"{name}_speed_tok_s"] = sum(speed for _, speed in matched) / len(
                matched
            )
            summary[f"{name}_time_source"] = "LM Studio server logs (window)"
            summary[f"{name}_speed_source"] = "LM Studio server logs (window)"
        else:
            summary[f"{name}_time_s"] = None
            summary[f"{name}_speed_tok_s"] = None
            summary[f"{name}_time_source"] = "unavailable"
            summary[f"{name}_speed_source"] = "unavailable"
            warnings.append(f"{name} timing unavailable or incomplete.")

    generation_speeds = [number(stats.get("tokensPerSecond")) for stats in outputs]
    if (
        expected
        and len(outputs) == expected
        and all(v is not None for v in generation_speeds)
    ):
        summary["model_generation_speed_tok_s"] = sum(generation_speeds) / len(
            generation_speeds
        )
    else:
        summary["model_generation_speed_tok_s"] = None
    for name in ("prompt", "generation"):
        speed_key = f"{name}_speed_tok_s"
        callback_speeds = [number(call.get(f"{name}_speed")) for call in calls]
        if (
            summary[speed_key] is None
            and calls
            and all(v is not None for v in callback_speeds)
        ):
            summary[speed_key] = sum(callback_speeds) / len(callback_speeds)
            summary[f"{name}_speed_source"] = "LangChain callbacks"
        if (
            summary[speed_key] is None
            and name == "generation"
            and summary["model_generation_speed_tok_s"] is not None
        ):
            summary[speed_key] = summary["model_generation_speed_tok_s"]
            summary[f"{name}_speed_source"] = "LM Studio model logs (window)"
        if summary[speed_key] is None:
            warnings.append(f"{name} speed unavailable or incomplete.")
    if outputs or timings:
        warnings.append(
            "LM Studio log metrics are time-window-associated, not request-ID verified; "
            "concurrent clients may affect them."
        )
    if (
        not inputs
        or not outputs
        or (calls and (inputs != len(calls) or len(outputs) != len(calls)))
    ):
        warnings.append(
            "LM Studio model input/output events were unavailable or incomplete."
        )
    if not server_events:
        warnings.append("LM Studio server events were unavailable.")
    summary["model_input_events"] = inputs
    summary["model_output_events"] = len(outputs)
    summary["server_events"] = len(server_events)
    summary["server_chat_request_events"] = request_events
    return summary, warnings, (inputs, len(outputs), len(server_events), request_events)


def save_result(
    path, timestamp, label, question, status, duration, monitor, summary, warnings
):
    resource_columns = ("cpu", "gpu", "ram_gib", "vram_gib")
    row = {
        "timestamp": timestamp,
        "configuration": label,
        "question": question,
        "status": status,
        "execution_time_s": duration,
    }
    for metric, column in zip(METRICS, resource_columns):
        values = [
            sample[metric] for sample in monitor.samples if sample[metric] is not None
        ]
        row[f"{column}_initial"] = monitor.samples[0][metric]
        row[f"{column}_peak"] = max(values) if values else None
        row[f"{column}_final"] = monitor.samples[-1][metric]
    row.update(summary)
    row["warnings"] = " | ".join(sorted(set(warnings)))
    path = Path(path)
    try:
        exists = path.exists() and path.stat().st_size > 0
        if exists:
            with path.open(encoding="utf-8", newline="") as file:
                if next(csv.reader(file), []) != list(row):
                    raise ValueError(
                        "existing CSV header does not match the benchmark format"
                    )
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"Benchmark warning: Could not save results to {path}: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Interactively benchmark the research agent."
    )
    parser.add_argument(
        "--label", default="baseline", help="Configuration label for CSV results."
    )
    parser.add_argument(
        "--csv", default="benchmark_results.csv", help="Results CSV path."
    )
    args = parser.parse_args(argv)
    model = ChatOpenAI(
        model=MODEL_NAME,
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
    )
    agent = create_agent(
        model,
        [web_search, extract_webpage],
        system_prompt=RESEARCH_SKILL,
        checkpointer=InMemorySaver(),
    )
    try:
        psutil.cpu_percent(interval=None)
    except (OSError, psutil.Error) as exc:
        print(f"Monitoring warning: CPU monitoring: {exc}")
    logs = LMStudioLogs()
    logs.start()
    print("Benchmark ready. Type 'exit' to quit.")
    try:
        while True:
            try:
                question = input("You: ").strip()
            except EOFError:
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break

            monitor = ResourceMonitor()
            model_metrics = ModelMetrics()
            timestamp = datetime.now().astimezone().isoformat()
            monitor.start()
            logs.begin()
            start = time.perf_counter()
            status = "error"
            run_warnings = []
            try:
                classifier = model.with_config({"callbacks": [model_metrics]})
                if not is_research_request(classifier, question):
                    status = "rejected"
                    answer = "I'm a specialized research assistant. Your request is out of my scope."
                else:
                    status = "accepted"
                    result = agent.invoke(
                        {"messages": [{"role": "user", "content": question}]},
                        config={
                            "configurable": {"thread_id": "research-session-1"},
                            "callbacks": [model_metrics],
                        },
                    )
                    final = result["messages"][-1]
                    answer = final.content
                    if not (answer.strip() if isinstance(answer, str) else answer):
                        metadata = getattr(final, "response_metadata", {}) or {}
                        reason = metadata.get("finish_reason", "unknown")
                        run_warnings.append(
                            f"Empty final response (last message type={final.type}, "
                            f"finish_reason={reason}); the model produced no answer text."
                        )
                        answer = (
                            "(The model returned an empty answer; see warnings below. "
                            "Likely cause: the context window filled up. Retry or narrow the question.)"
                        )
            except Exception as exc:
                answer = f"Error: {exc}"
                run_warnings.append(answer)
            finally:
                duration = time.perf_counter() - start
                end_ms = time.time() * 1000
                monitor.stop()

            print(f"\nAgent: {answer}")
            events, log_warnings = logs.finish(end_ms)
            summary, metric_warnings, counts = inference_summary(
                model_metrics.calls, events
            )
            run_warnings.extend(monitor.errors)
            run_warnings.extend(log_warnings)
            run_warnings.extend(metric_warnings)
            monitor.display(duration)
            model_metrics.display()
            print("\n--- Inference summary (totals; speeds are per-call averages) ---")
            for name in ("prompt", "generation"):
                speed = summary[f"{name}_speed_tok_s"]
                seconds = summary[f"{name}_time_s"]
                print(
                    f"{name.title()}: speed {speed if speed is not None else 'N/A'} tok/s "
                    f"[{summary[f'{name}_speed_source']}]; "
                    f"time {seconds if seconds is not None else 'N/A'} s "
                    f"[{summary[f'{name}_time_source']}]"
                )
            for name in ("input_tokens", "output_tokens", "total_tokens"):
                value = summary[name]
                print(
                    f"{name}: {value if value is not None else 'N/A'} [{summary[f'{name}_source']}]"
                )
            model_speed = summary["model_generation_speed_tok_s"]
            print(
                f"Model log generation speed: {model_speed if model_speed is not None else 'N/A'} "
                "tok/s [LM Studio model logs (window)]"
            )
            print(
                f"LM Studio events: {counts[0]} inputs, {counts[1]} outputs, "
                f"{counts[2]} server events ({counts[3]} chat requests)"
            )
            for warning in sorted(set(run_warnings)):
                print(f"Benchmark warning: {warning}")
            save_result(
                args.csv,
                timestamp,
                args.label,
                question,
                status,
                duration,
                monitor,
                summary,
                run_warnings,
            )
            print()
    finally:
        logs.close()


if __name__ == "__main__":
    main()
