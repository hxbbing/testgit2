#!/usr/bin/env python3
"""用 vLLM 运行 VerilogEval v1/v2 和 RTLLM。依赖 Python 3.10+。

在存放 verilog-eval-v1、verilog-eval-2 和 RTLLM 的目录下运行，或指定 --root。
    python benchmark_infer.py --model /path/to/model
    python benchmark_infer.py --model /path/to/model --dry-run
    python benchmark_infer.py --model /path/to/model --benchmarks v2 --tasks spec-to-rtl --modes low

VerilogEval 默认调用各自仓库中的评测脚本，RTLLM 只生成 .v 文件。
--batch-size 控制一次送入的题数，--samples 控制 v1 和 RTLLM 每题采样数。
重复运行会替换同名样本文件并追加分数。可用 --fold-idx 区分不同轮次的样本。
"""

import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Iterator, TextIO

LOG = logging.getLogger(__name__)
V1_SPLITS = ("Machine", "Human")
V2_TASKS = ("code-complete-iccad2023", "spec-to-rtl")
# 严格沿用原实验的温度、top_p 和每题样本数。
V2_MODES = {"high": (0.85, 0.95, 20), "low": (0.0, 0.01, 1)}
TEMPERATURES = (0.2, 0.5, 0.8)
SYSTEM_PROMPT = "You are a helpful assistant."
RTLLM_SUFFIX = "\n\nGive me the complete code."
RTLLM_HINT = (
    "If there are sub modules in the code, you need to implement them "
    "to form a complete executable Verilog code."
)


# ---- 源代码提取 ------------------------------------------------------------

_FENCE = re.compile(r"```(.*?)```", re.DOTALL)
_LANGUAGE = re.compile(r"[ \t]*(?:verilog|systemverilog|sv|v)\b\s*", re.IGNORECASE)
_SECTION = re.compile(r"^[ \t]*(?:##[ \t]+Code Implementation\b[:：]?|</think>)", re.I | re.M)
# 先匹配字符串和转义标识符，避免把其中的 //、/* 或分号当成语法。
_TOKENS = re.compile(
    r'"(?:\\.|[^"\\])*"|\\\S+|//[^\r\n]*|/\*.*?\*/|'
    r'(?<![\w$])(?:module|macromodule|endmodule|import)(?![\w$])|;',
    re.DOTALL,
)


def get_code(file_content: str) -> str:
    """保留最终答案中最后一个 Verilog 代码块，也接受无标签代码和裸 RTL。"""
    answer = re.sub(r"^\s*<think>.*?</think>", "", file_content, count=1, flags=re.S)
    answer = _SECTION.split(answer)[-1]
    tagged = plain = None
    for block in _FENCE.finditer(answer):
        source = block[1]
        label = _LANGUAGE.match(source)
        if label:
            tagged = source[label.end():]
        elif source.lstrip(" \t").startswith(("\n", "\r")):
            plain = source.split("\n", 1)[-1]
    if tagged is not None:
        return tagged
    return plain if plain is not None else answer


def get_code_wo_notes(file_content: str) -> str:
    def uncomment(match: re.Match) -> str:
        token = match[0]
        if token.startswith("//"):
            return ""
        if token.startswith("/*"):
            return "\n" if "\n" in token else " "
        return token

    clean = _TOKENS.sub(uncomment, get_code(file_content))
    return "\n".join(line.rstrip() for line in clean.splitlines() if line.strip())


def _split_module(source: str) -> tuple[str, str]:
    """按模块声明的结束分号切分，允许参数、包导入和单行模块。"""
    in_module = in_import = False
    for match in _TOKENS.finditer(source):
        token = match[0]
        if token == "endmodule":
            # 补全可能从顶层模块体开始，后面再定义若干个子模块。
            break
        if token in ("module", "macromodule"):
            in_module = True
        elif in_module and token == "import":
            in_import = True
        elif in_module and token == ";":
            if in_import:
                in_import = False
                continue
            end = match.end()
            body = source[end:].removeprefix("\r\n").removeprefix("\n")
            return source[:end], body.rstrip("\r\n")
    return "", source


def extract_verilog(content: str) -> tuple[str, str]:
    return _split_module(get_code(content))


def _response(text: str) -> dict:
    code = get_code_wo_notes(text)
    header, body = _split_module(code)
    return {
        "full_code": code,
        "code_header": header,
        "code_body": body or code,
        "direct_output": text,
    }


# ---- pass@k 与评测脚本 -----------------------------------------------------

def calculate_task_pass_at_k(input_file_path, k=5, *, expected_trials=20):
    """返回各任务的 pass@k 和宏平均。兼容原脚本，k 超过样本数时取全部样本。"""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k 必须是正整数")
    totals, correct = Counter(), Counter()
    with open(input_file_path, encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                task_id, score = row["task_id"], float(row["score"])
                if not isinstance(task_id, (int, str)) or not math.isfinite(score):
                    raise ValueError("task_id 或 score 无效")
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                warnings.warn(f"{input_file_path} 第 {number} 行已跳过，{exc}")
                continue
            totals[task_id] += 1
            correct[task_id] += int(score == 1.0)

    rates = {}
    for task_id, total in totals.items():
        if expected_trials is not None and total != expected_trials:
            warnings.warn(f"任务 {task_id} 实际尝试 {total} 次，预期 {expected_trials} 次")
        draws = min(k, total)
        failures = total - correct[task_id]
        rates[task_id] = round(1 - math.comb(failures, draws) / math.comb(total, draws), 4)
    mean = round(sum(rates.values()) / len(rates), 4) if rates else 0.0
    return rates, mean


_METRIC = re.compile(
    r"""\bpass@(\d+)['"]?\s*[:=]\s*(?:(?:np|numpy)\.float\d+\(\s*)?"""
    r"""([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\)?[ \t]*(%?)"""
)


def parse_out(text, mode="high"):
    """解析 Python/JSON 字典或逐行的 pass@k，未匹配时返回原日志。"""
    output = getattr(text, "stdout", text)
    log = output.decode(errors="replace") if isinstance(output, bytes) else str(output)
    rates = {}
    for k, value, percent in _METRIC.findall(log):
        if mode == "low" and k != "1":
            continue
        rate = float(value) / (100 if percent else 1)
        if not 0 <= rate <= 1:
            raise ValueError(f"pass@{k} 超出概率范围，评测输出为 {value}{percent}")
        rates[f"pass@{k}"] = rate
    return rates or log


def write_to_txt(file_name, content, mode="a", write_signal=True):
    if write_signal:
        with open(file_name, mode, encoding="utf-8") as stream:
            stream.write(str(content))


@contextmanager
def _atomic_output(path: Path) -> Iterator[TextIO]:
    """写完后才替换目的文件，推理中断时保留上次成功的结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@dataclass(frozen=True)
class Run:
    suite: str
    source: Path
    output: Path
    temperature: float
    top_p: float | None
    samples: int
    evaluator: Path | None = None
    problems: Path | None = None

    @property
    def full_module(self) -> bool:
        return self.suite == "v2" and self.source.stem == "spec-to-rtl"


def _evaluate(run: Run, model_name: str, root: Path) -> None:
    command = [
        sys.executable, str(run.evaluator), str(run.output),
        "--problem_file", str(run.problems),
    ]
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"评测失败，退出码 {result.returncode}，样本已保留在 {run.output}\n"
            f"{result.stdout[-1000:]}\n{result.stderr[-2000:]}"
        )
    mode = "low" if run.samples == 1 else "high"
    rates = parse_out(result, mode)
    if not isinstance(rates, dict):
        rates = parse_out(result.stderr, mode)
    if not isinstance(rates, dict) or "pass@1" not in rates:
        raise RuntimeError(
            f"未解析到 pass@1，样本已保留在 {run.output}\n"
            f"{result.stdout[-1000:]}\n{result.stderr[-1000:]}"
        )
    score_path = run.output.parent.parent / f"{run.output.stem}_score.jsonl"
    write_to_txt(score_path, json.dumps({**rates, "model": model_name}) + "\n")
    LOG.info("%s  %s", run.output.name, rates)


# ---- 数据集适配 ------------------------------------------------------------

def _component(value) -> str:
    """数据集标识符只能占用一级路径。"""
    name = str(value)
    if name in ("", ".", "..") or any(c in name for c in "/\\\x00"):
        raise ValueError(f"无效的文件名或目录名 {name!r}")
    return name


@dataclass(frozen=True)
class Problem:
    prompt: str
    fields: dict

    def record(self, result: dict, full_module: bool) -> dict:
        row = self.fields.copy()
        if full_module:
            row["interface"] = result["code_header"]
        raw = result["direct_output"]
        row.update(
            completion=result["full_code" if full_module else "code_body"],
            full_code=result["full_code"],
            code_header=result["code_header"],
            redes=raw,
            maintain=row["description"] in raw,
        )
        return row


def _problem(suite: str, row: dict) -> Problem:
    task_id = row["task_id"]
    if not isinstance(task_id, (str, int)) or task_id == "":
        raise ValueError("task_id 应为非空字符串或整数")
    description = row["prompt" if suite == "v2" else "description"]
    if not isinstance(description, str):
        raise ValueError("题目描述必须为字符串")
    fields = {"task_id": task_id, "description": description}
    if suite == "v1":
        fields["prompt"] = row["prompt"]
        prompt = description.strip() + "\n" + row["prompt"].strip()
    elif suite == "v2":
        fields["interface"] = row["interface"]
        prompt = description
    else:
        _component(task_id)
        prompt = description.replace(RTLLM_SUFFIX, RTLLM_HINT + RTLLM_SUFFIX).strip()
    return Problem(prompt, fields)


def _load_problems(run: Run) -> list[Problem]:
    problems, seen = [], set()
    with run.source.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                problem = _problem(run.suite, json.loads(line))
                key = str(problem.fields["task_id"])
                if key in seen:
                    raise ValueError(f"重复 task_id {key!r}")
                seen.add(key)
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise ValueError(f"{run.source} 第 {number} 行数据错误，{exc}") from exc
            problems.append(problem)
    if not problems:
        raise ValueError(f"数据集为空，{run.source}")
    return problems


def _write_rtllm(output: Path, samples: Iterator[tuple[Problem, int, dict]]) -> None:
    """整轮推理成功后再发布各题的源文件，避免中途失败时混入新旧样本。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging)
        for problem, index, result in samples:
            path = pending / f"test_{index}" / f"{problem.fields['task_id']}.v"
            path.parent.mkdir(exist_ok=True)
            path.write_text(result["full_code"], encoding="utf-8")

        if not output.exists():
            pending.rename(output)
            return
        # 不删除用户已有的其他文件。缩减样本数或题目集时提醒使用独立目录。
        if any(not (pending / p.relative_to(output)).exists() for p in output.glob("test_*/*.v")):
            LOG.warning("%s 中有本轮未覆盖的旧样本，建议用 --fold-idx 分开保存", output)
        for path in pending.glob("test_*/*.v"):
            dest = output / path.relative_to(pending)
            dest.parent.mkdir(exist_ok=True)
            path.replace(dest)


# ---- 共用推理流程 ----------------------------------------------------------

class VerilogGenBenchmark:
    """每个实例只加载一次模型。导入本模块和检查数据时均无需安装 vLLM。"""

    def __init__(
        self, model_path, use_template=True, *, root=".", output_dir=None,
        batch_size=16, max_model_len=16384, max_tokens=None, tensor_parallel_size=1,
        skip_eval=False, dry_run=False,
    ):
        self.model_path = str(model_path)
        parts = self.model_path.replace("\\", "/").rstrip("/").split("/")
        suffix = parts[parts.index("models") + 1:] if "models" in parts else parts[-3:]
        name = "_".join(suffix) or parts[-1]
        self.model_name = _component(Path(name).resolve().name if name in (".", "..") else name)
        self.use_template = use_template
        self.root = Path(root).expanduser().resolve()
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else self.root
        self.batch_size = batch_size
        self.max_tokens = max_model_len if max_tokens is None else max_tokens
        if min(batch_size, max_model_len, self.max_tokens, tensor_parallel_size) < 1:
            raise ValueError("批量大小、上下文长度、生成长度和并行度必须为正整数")
        self.model_options = {"model": self.model_path, "max_model_len": max_model_len}
        if tensor_parallel_size != 1:
            self.model_options["tensor_parallel_size"] = tensor_parallel_size
        self.skip_eval = skip_eval
        self.dry_run = dry_run
        self.llm = None

    def sampling_parameters(self, temperature, top_p=None, *, n=1):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=temperature, top_p=1.0 if top_p is None else top_p,
            max_tokens=self.max_tokens, n=n,
        )

    def get_response(self, Prompts, sampling_params, response_batch=20):
        """返回按题目、样本编号排列的结果。兼容旧调用者传入的单样本参数。"""
        if not Prompts:
            return []
        n = sampling_params.n
        if response_batch < 1 or n not in (1, response_batch):
            raise ValueError("SamplingParams.n 必须为 1 或等于每题样本数")
        if self.llm is None:
            from vllm import LLM

            self.llm = LLM(**self.model_options)

        # 正常评测由 vLLM 的 n 一次采样，只有旧接口显式传入 n=1 时才重复请求。
        requests = [p for p in Prompts for _ in range(response_batch // n)]
        if self.use_template:
            messages = [
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
                for p in requests
            ]
            outputs = self.llm.chat(messages=messages, sampling_params=sampling_params, use_tqdm=True)
        else:
            outputs = self.llm.generate(requests, sampling_params=sampling_params, use_tqdm=True)

        if len(outputs) != len(requests):
            raise RuntimeError(f"发送了 {len(requests)} 个请求，收到 {len(outputs)} 个结果")
        results = []
        for index, request in enumerate(outputs):
            if len(request.outputs) != n:
                raise RuntimeError(f"批内请求 {index} 预期 {n} 条，收到 {len(request.outputs)} 条")
            for sample in request.outputs:
                if getattr(sample, "finish_reason", None) == "length":
                    LOG.warning("批内请求 %s 达到长度上限，生成内容可能被截断", index)
                results.append(_response(sample.text))
        return results

    def _generate(self, run: Run, problems: list[Problem]) -> Iterator[tuple[Problem, int, dict]]:
        # 旧的自定义温度接口允许在 T=0 时显式请求多份结果。贪心解码每次只能取一条。
        n = 1 if run.temperature == 0 else run.samples
        params = self.sampling_parameters(run.temperature, run.top_p, n=n)
        for start in range(0, len(problems), self.batch_size):
            batch = problems[start:start + self.batch_size]
            results = self.get_response([p.prompt for p in batch], params, run.samples)
            for index, result in enumerate(results):
                task_index, sample_index = divmod(index, run.samples)
                yield batch[task_index], sample_index, result

    def _run(self, run: Run) -> None:
        if not math.isfinite(run.temperature) or run.temperature < 0 or run.samples < 1:
            raise ValueError("温度必须是非负有限数，每题样本数必须大于零")
        if run.top_p is not None and not 0 < run.top_p <= 1:
            raise ValueError("top_p 必须在 (0, 1] 范围内")
        problems = _load_problems(run)
        evaluate = run.evaluator is not None and not self.skip_eval
        if evaluate:
            for path in (run.evaluator, run.problems):
                if not path or not path.is_file():
                    raise FileNotFoundError(f"找不到评测脚本或题目文件 {path}")
        LOG.info(
            "%s | %d 题 × %d 条 | T=%s, top_p=%s | %s",
            run.source.name, len(problems), run.samples, run.temperature,
            1.0 if run.top_p is None else run.top_p, run.output,
        )
        if self.dry_run:
            return

        samples = self._generate(run, problems)
        if run.suite == "rtllm":
            _write_rtllm(run.output, samples)
            return

        with _atomic_output(run.output) as stream:
            for problem, _, result in samples:
                row = problem.record(result, run.full_module)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if evaluate:
            _evaluate(run, self.model_name, self.root)

    def run_VerilogEval_v1(self, temperature, top_p=None, response_batch=20, GType=None, fold_idx=""):
        repo = self.root / "verilog-eval-v1"
        dest = self.output_dir / "VerilogEval-v1" / _component(f"{self.model_name}-{fold_idx}")
        splits = V1_SPLITS if GType is None else GType
        if isinstance(splits, str):
            splits = (splits,)
        for split in splits:
            stem = f"VerilogEval_{_component(split)}"
            self._run(Run(
                suite="v1", source=repo / "CompleteData" / f"{stem}.jsonl",
                output=dest / f"{stem}_temp{temperature}.jsonl",
                temperature=temperature, top_p=top_p, samples=1 if temperature == 0 else response_batch,
                evaluator=repo / "verilog_eval" / "evaluate_functional_correctness.py",
                problems=repo / "data" / f"{stem}.jsonl",
            ))

    def _v2(self, task, label, directory, temperature, top_p, samples):
        repo = self.root / "verilog-eval-2"
        source = repo / "Tasks" / f"{_component(task)}.jsonl"
        dest = self.output_dir / "VerilogEval-v2" / task / _component(directory)
        self._run(Run(
            suite="v2", source=source, output=dest / f"VerilogEval_{label}.jsonl",
            temperature=temperature, top_p=top_p, samples=samples,
            evaluator=repo / "evaluation" / "evaluate_functional_correctness.py",
            problems=source,
        ))

    def run_VerilogEval_v2(self, task=V2_TASKS[0], mode="high", fold_idx=""):
        if mode not in V2_MODES:
            raise ValueError(f"不支持的 v2 模式 {mode!r}，请使用 high 或 low")
        self._v2(task, mode, f"{self.model_name}-{fold_idx}", *V2_MODES[mode])

    def run_VerilogEval_v2_with_temperature(
        self, task=V2_TASKS[0], temperature=0.0, top_p=None, response_batch=20,
    ):
        self._v2(task, temperature, self.model_name, temperature, top_p, response_batch)

    def run_RTLLM_v1(self, temperature, response_batch=20, fold_idx=""):
        dest = self.output_dir / "RTLLM_Benchmark" / _component(f"{self.model_name}{fold_idx}")
        self._run(Run(
            suite="rtllm", source=self.root / "RTLLM" / "complete_data.jsonl",
            output=dest / f"temperature_{temperature}",
            temperature=temperature, top_p=None, samples=1 if temperature == 0 else response_batch,
        ))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="运行 VerilogEval 和 RTLLM。只指定 --model 时执行原脚本的完整实验。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="模型目录或模型 ID")
    parser.add_argument("--root", type=Path, default=Path("."), help="包含各基准仓库的目录")
    parser.add_argument("--output-dir", type=Path, help="输出根目录，省略时与 --root 一致")
    parser.add_argument("--fold-idx", default="", help="追加到原模型目录名的实验编号")
    parser.add_argument("--benchmarks", nargs="+", choices=("v2", "rtllm", "v1"),
                        default=("v2", "rtllm", "v1"), help="选择要运行的基准")
    parser.add_argument("--tasks", nargs="+", choices=V2_TASKS, default=V2_TASKS, help="v2 任务")
    parser.add_argument("--modes", nargs="+", choices=V2_MODES, default=tuple(V2_MODES),
                        help="v2 模式，high 为 0.85/0.95/20，low 为 0/0.01/1")
    parser.add_argument("--splits", nargs="+", choices=V1_SPLITS, default=V1_SPLITS, help="v1 子集")
    parser.add_argument("--temperatures", nargs="+", type=float, default=TEMPERATURES,
                        help="v1 和 RTLLM 的温度列表")
    parser.add_argument("--samples", type=int, default=20, help="v1 和 RTLLM 的每题样本数，零温度固定为 1")
    parser.add_argument("--batch-size", type=int, default=16, help="每批题目数")
    parser.add_argument("--max-model-len", type=int, default=16384, help="上下文窗口长度")
    parser.add_argument("--max-tokens", type=int, help="生成 token 上限，省略时与上下文窗口长度一致")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="张量并行度")
    parser.add_argument("--no-template", action="store_true", help="直接生成，不使用聊天模板")
    parser.add_argument("--skip-eval", action="store_true", help="仅生成，跳过 VerilogEval 评测")
    parser.add_argument("--dry-run", action="store_true", help="只检查输入和运行配置，不加载模型或写入文件")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.samples < 1 or any(t < 0 or not math.isfinite(t) for t in args.temperatures):
        parser.error("样本数必须为正整数，温度必须为非负有限数")
    try:
        bench = VerilogGenBenchmark(
            args.model, use_template=not args.no_template, root=args.root, output_dir=args.output_dir,
            batch_size=args.batch_size, max_model_len=args.max_model_len, max_tokens=args.max_tokens,
            tensor_parallel_size=args.tensor_parallel_size, skip_eval=args.skip_eval, dry_run=args.dry_run,
        )
        if "v2" in args.benchmarks:
            for task in args.tasks:
                for mode in args.modes:
                    bench.run_VerilogEval_v2(task, mode, args.fold_idx)
        for temperature in args.temperatures:
            if "rtllm" in args.benchmarks:
                bench.run_RTLLM_v1(temperature, args.samples, args.fold_idx)
            if "v1" in args.benchmarks:
                bench.run_VerilogEval_v1(
                    temperature, response_batch=args.samples, GType=args.splits, fold_idx=args.fold_idx,
                )
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
