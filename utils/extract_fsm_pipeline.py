#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extract_fsm_pipeline.py

完整的FSM提取流水线：
  1. 调用Yosys提取FSM（保持原始状态编码）
  2. 生成KISS和DOT文件
  3. 用Verilog中的状态名替换二进制编码
  4. 用ctrl inputs信息注释边的条件

用法示例:
  python3 extract_fsm_pipeline.py combination_lock.v
  python3 extract_fsm_pipeline.py combination_lock.v --top combination_lock
"""

import argparse
import os
import re
import subprocess
import sys
from typing import Dict, List


# ============================================================
# 第一部分：调用Yosys提取FSM
# ============================================================

def run_yosys_fsm_extract(verilog_file: str, top_module: str, output_dir: str, timeout: int = 60):
    """
    调用Yosys提取FSM，生成KISS文件和日志文件
    使用 -norecode 保持原始状态编码
    """
    base_name = os.path.splitext(os.path.basename(verilog_file))[0]
    kiss_file = os.path.join(output_dir, f"{base_name}_fsm.kiss")
    log_file = os.path.join(output_dir, f"{base_name}_fsm.log")

    # Yosys脚本：使用 -norecode 保持原始编码，-origenc 导出原始编码
    yosys_script = f"""
read_verilog -sv {verilog_file}
hierarchy -check -top {top_module}
proc
opt -nodffe -nosdff
fsm -nomap -norecode
fsm_info
fsm_export -origenc -o {kiss_file}
"""

    print(f"[INFO] 正在运行Yosys处理 {verilog_file}...")

    try:
        process = subprocess.Popen(
            ['yosys', '-p', yosys_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT
        )
        stdout, _ = process.communicate(timeout=timeout)
        log_content = stdout.decode('utf-8')

        # 保存日志
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(log_content)
        print(f"[OK] 已生成日志文件: {log_file}")

        # 不再以返回码判断失败，而是检查KISS文件是否生成
        # if process.returncode != 0:
        #     print(f"[ERROR] Yosys执行失败，请检查日志: {log_file}")
        #     return None, None, None

        # 检查KISS文件是否生成（这才是真正的成功标准）
        if not os.path.exists(kiss_file) or os.path.getsize(kiss_file) == 0:
            print(f"[WARN] 未生成有效的KISS文件，该模块可能不包含可识别的FSM")
            if process.returncode != 0:
                print(f"[INFO] Yosys返回码: {process.returncode}，详情请查看日志: {log_file}")
            return None, None, log_content

        print(f"[OK] 已生成KISS文件: {kiss_file}")
        return kiss_file, log_file, log_content

    except subprocess.TimeoutExpired:
        process.kill()
        print(f"[ERROR] Yosys处理超时（{timeout}秒）")
        return None, None, None
    except FileNotFoundError:
        print("[ERROR] 找不到Yosys命令，请确保Yosys已安装且在PATH中")
        return None, None, None


# ============================================================
# 第二部分：KISS转DOT（内联kiss2dot.py功能）
# ============================================================

def kiss_to_dot(kiss_file: str, dot_file: str):
    """
    将KISS文件转换为DOT格式
    """
    lines = []
    lines.append("digraph fsm {")

    with open(kiss_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("."):
                continue
            parts = line.split()
            if len(parts) >= 4:
                in_bits, from_state, to_state, out_bits = parts[0], parts[1], parts[2], parts[3]
                label = f'IN={in_bits.replace("-", "?")},\\nOUT={out_bits.replace("-", "?")}'
                lines.append(f'{from_state} -> {to_state} [label="{label}"];')

    lines.append("}")

    with open(dot_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    print(f"[OK] 已生成DOT文件: {dot_file}")
    return dot_file


# ============================================================
# 第三部分：从Verilog提取状态编码（内联auto_name_fsm_from_verilog.py）
# ============================================================

def extract_module_name_from_verilog(verilog_file: str) -> str:
    """
    从Verilog文件中提取第一个模块名
    """
    with open(verilog_file, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # 匹配 module 模块名 (可能有参数列表)
    # module uart_rx #(...) (...);
    # module uart_rx (...);
    m = re.search(r'\bmodule\s+(\w+)\s*(?:#|\()', text)
    if m:
        return m.group(1)
    
    # 如果没找到，返回None
    return None

def extract_state_encoding_from_verilog(verilog_file: str) -> Dict[str, str]:
    """
    从Verilog中解析状态编码定义
    返回: { "000": "IDLE", "001": "STATE1", ... }
    """
    with open(verilog_file, 'r', encoding='utf-8') as f:
        text = f.read()

    code2name: Dict[str, str] = {}

    # 1) 匹配 localparam / parameter 声明
    decl_pat = re.compile(
        r"(?:localparam|parameter)\s+"
        r"(?:\[[^]]+\]\s*)?"
        r"([^;]+);"
    )

    item_pat = re.compile(
        r"(\w+)\s*=\s*\d+'\s*[bB]([01xzXZ_]+)"
    )

    for decl_body in decl_pat.findall(text):
        for item in decl_body.split(","):
            item = item.strip()
            if not item:
                continue
            m = item_pat.search(item)
            if not m:
                continue
            name, bits = m.group(1), m.group(2)
            clean_bits = bits.replace("_", "").lower()
            if all(ch in "01" for ch in clean_bits):
                code2name[clean_bits] = name

    # 2) 支持 typedef enum 形式
    enum_pat = re.compile(
        r"typedef\s+enum\s+logic\s*\[[^]]+\]\s*{([^}]+)}", re.S
    )
    for m in enum_pat.finditer(text):
        body = m.group(1)
        for item in body.split(","):
            item = item.strip()
            if not item or "=" not in item:
                continue
            name, rhs = item.split("=", 1)
            name = name.strip()
            rhs = rhs.strip()
            m_bits = re.search(r"\d+'\s*[bB]([01xzXZ_]+)", rhs)
            if m_bits:
                bits = m_bits.group(1).replace("_", "").lower()
                if all(ch in "01" for ch in bits):
                    code2name[bits] = name

    return code2name


def rename_kiss_with_codes(kiss_file: str, output_file: str, code2name: Dict[str, str]):
    """
    用状态名替换KISS文件中的二进制编码
    """
    with open(kiss_file, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()

    out_lines = []
    for raw in lines:
        s = raw.strip()

        if not s or s.startswith("#"):
            out_lines.append(raw)
            continue

        # reset行: .r 000
        if s.startswith(".r"):
            parts = s.split()
            if len(parts) >= 2 and parts[1] in code2name:
                parts[1] = code2name[parts[1]]
            out_lines.append(" ".join(parts))
            continue

        # 转移行: <input> <cur_state> <next_state> <output>
        if s[0] in ("-", "0", "1"):
            parts = s.split()
            if len(parts) >= 4:
                if parts[1] in code2name:
                    parts[1] = code2name[parts[1]]
                if parts[2] in code2name:
                    parts[2] = code2name[parts[2]]
                out_lines.append(" ".join(parts))
                continue

        out_lines.append(raw)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(out_lines))

    print(f"[OK] 已生成带状态名的KISS文件: {output_file}")


def rename_dot_with_codes(dot_file: str, output_file: str, code2name: Dict[str, str]):
    """
    用状态名替换DOT文件中的二进制状态编码
    只替换边的起点和终点状态，不替换label中的内容
    """
    with open(dot_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        # 匹配边定义: from_state -> to_state [label="..."];
        edge_match = re.match(r'^(\s*)(\S+)\s*->\s*(\S+)\s*(\[.*)$', line)
        if edge_match:
            indent = edge_match.group(1)
            from_state = edge_match.group(2)
            to_state = edge_match.group(3)
            rest = edge_match.group(4)  # [label="..."];
            
            # 只替换起点和终点状态名
            if from_state in code2name:
                from_state = code2name[from_state]
            if to_state in code2name:
                to_state = code2name[to_state]
            
            line = f'{indent}{from_state} -> {to_state} {rest}\n'
        
        new_lines.append(line)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    print(f"[OK] 已生成带状态名的DOT文件: {output_file}")


# ============================================================
# 第四部分：注释边的条件（内联annotate_fsm_dot_inputs.py）
# ============================================================

def parse_ctrl_inputs_from_log(log_content: str) -> List[str]:
    """
    从Yosys日志中解析 ctrl inputs
    """
    matches = list(re.finditer(r"ctrl inputs:\s*\{([^}]*)\}", log_content))
    if not matches:
        return []

    body = matches[-1].group(1)
    tokens = [t for t in re.split(r"\s+", body.strip()) if t]
    return tokens


def load_verilog_lines(verilog_file: str) -> List[str]:
    """加载Verilog源文件行（1-based索引）"""
    with open(verilog_file, 'r', encoding='utf-8') as f:
        return [""] + f.read().splitlines()


def pretty_name_for_ctrl_signal(sig: str, verilog_lines: List[str]) -> str:
    """
    将ctrl信号名转换为人类可读形式
    """
    if sig.startswith("\\"):
        sig_core = sig[1:]
    else:
        sig_core = sig

    # 常见信号名直接返回
    if "din_valid" in sig_core:
        return "din_valid"

    # 匹配 $eq$xxx.v:LINE$..
    m = re.search(r"\.v:(\d+)\$", sig_core)
    if m:
        line_no = int(m.group(1))
        if 0 < line_no < len(verilog_lines):
            line = verilog_lines[line_no]
            # 尝试匹配比较表达式
            for pattern in [
                r"(\w+\s*==\s*\d+'h[0-9a-fA-F]+)",
                r"(\w+\s*==\s*\d+'d[0-9]+)",
                r"(\w+\s*==\s*\d+'b[01]+)",
                r"(\w+\s*==\s*[^ )&;]+)"
            ]:
                m_cmp = re.search(pattern, line)
                if m_cmp:
                    return m_cmp.group(1).replace(" ", "")
        return sig_core

    return sig_core


def annotate_dot_with_conditions(dot_file: str, output_file: str, 
                                  ctrl_signals: List[str], verilog_lines: List[str]):
    """
    给DOT文件的边添加条件注释
    """
    if not ctrl_signals:
        print("[WARN] 未找到ctrl inputs，跳过条件注释")
        # 直接复制
        with open(dot_file, 'r', encoding='utf-8') as f:
            content = f.read()
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(content)
        return

    ctrl_pretty = [pretty_name_for_ctrl_signal(s, verilog_lines) for s in ctrl_signals]
    print(f"[INFO] ctrl inputs: {ctrl_signals}")
    print(f"[INFO] 可读名称: {ctrl_pretty}")

    with open(dot_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        m = re.search(r'label="([^"]*)"', line)
        if m:
            old_label = m.group(1)
            new_label = annotate_label(old_label, ctrl_pretty)
            line = re.sub(r'label="[^"]*"', f'label="{new_label}"', line)
        new_lines.append(line)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    print(f"[OK] 已生成带条件注释的DOT文件: {output_file}")


def annotate_label(label: str, ctrl_pretty: List[str]) -> str:
    """
    给单个label添加条件注释
    """
    m = re.search(r'IN=([01\?]+),\\nOUT=([01\?]+)', label)
    if not m:
        return label

    pattern = m.group(1)
    out_bits = m.group(2)

    if len(pattern) != len(ctrl_pretty):
        return label

    conds = []
    for i, ch in enumerate(pattern):
        if ch == "?":
            continue
        sig_name = ctrl_pretty[i]
        if ch == "1":
            conds.append(sig_name)
        else:
            conds.append("!" + sig_name)

    cond_str = " & ".join(conds) if conds else "true"
    new_label = f'IN={pattern} ({cond_str}),\\nOUT={out_bits}'

    return re.sub(r'IN=[01\?]+,\\nOUT=[01\?]+', new_label, label)


# ============================================================
# 主函数：整合流水线
# ============================================================

def process_verilog_file(verilog_file: str, top_module: str = None, 
                          output_dir: str = None, timeout: int = 60):
    """
    处理单个Verilog文件的完整流水线
    """
    if not os.path.exists(verilog_file):
        print(f"[ERROR] 文件不存在: {verilog_file}")
        return False

    base_name = os.path.splitext(os.path.basename(verilog_file))[0]

    # 默认顶层模块名：优先从Verilog中提取，否则使用文件名
    if top_module is None:
        extracted_module = extract_module_name_from_verilog(verilog_file)
        if extracted_module:
            top_module = extracted_module
            print(f"[INFO] 从Verilog中检测到模块名: {top_module}")
        else:
            top_module = base_name
            print(f"[WARN] 未能从Verilog中提取模块名，使用文件名: {top_module}")

    # 默认输出目录为Verilog文件所在目录
    if output_dir is None:
        output_dir = os.path.dirname(verilog_file) or "."

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"处理文件: {verilog_file}")
    print(f"顶层模块: {top_module}")
    print(f"输出目录: {output_dir}")
    print(f"{'='*60}")

    # Step 1: 运行Yosys提取FSM
    kiss_file, log_file, log_content = run_yosys_fsm_extract(
        verilog_file, top_module, output_dir, timeout
    )

    if kiss_file is None:
        return False

    # Step 2: KISS转DOT
    dot_file = os.path.join(output_dir, f"{base_name}_fsm.dot")
    kiss_to_dot(kiss_file, dot_file)

    # Step 3: 从Verilog提取状态编码并替换
    code2name = extract_state_encoding_from_verilog(verilog_file)

    if code2name:
        print(f"[INFO] 从Verilog解析到的状态编码:")
        for bits, name in sorted(code2name.items()):
            print(f"  {bits} -> {name}")

        # 生成带状态名的KISS和DOT
        named_kiss = os.path.join(output_dir, f"{base_name}_fsm_named.kiss")
        named_dot = os.path.join(output_dir, f"{base_name}_fsm_named.dot")

        rename_kiss_with_codes(kiss_file, named_kiss, code2name)
        rename_dot_with_codes(dot_file, named_dot, code2name)
    else:
        print("[WARN] 未能从Verilog中解析到状态编码定义，跳过状态名替换")
        named_dot = dot_file

    # Step 4: 添加条件注释
    if log_content:
        ctrl_signals = parse_ctrl_inputs_from_log(log_content)
        verilog_lines = load_verilog_lines(verilog_file)

        annotated_dot = os.path.join(output_dir, f"{base_name}_fsm_annotated.dot")
        annotate_dot_with_conditions(named_dot, annotated_dot, ctrl_signals, verilog_lines)

    print(f"\n[完成] FSM提取流水线执行完毕!")
    return True


# ============================================================
# 批量处理功能
# ============================================================

def process_directory(input_dir: str, timeout: int = 60):
    """
    批量处理目录中所有子文件夹的.v文件
    目录结构: input_dir/子目录/*.v
    """
    import glob
    
    if not os.path.isdir(input_dir):
        print(f"[ERROR] 目录不存在: {input_dir}")
        return False
    
    # 递归查找所有.v文件
    verilog_files = glob.glob(os.path.join(input_dir, "**", "*.v"), recursive=True)
    
    if not verilog_files:
        print(f"[WARN] 在 {input_dir} 目录下未找到.v文件")
        return False
    
    print(f"[INFO] 找到 {len(verilog_files)} 个Verilog文件需要处理")
    
    success_count = 0
    fail_count = 0
    no_fsm_count = 0
    
    for i, vfile in enumerate(verilog_files, 1):
        print(f"\n[{i}/{len(verilog_files)}] ", end="")
        
        try:
            result = process_verilog_file(vfile, timeout=timeout)
            if result:
                success_count += 1
            else:
                # 区分是没有FSM还是真正失败
                no_fsm_count += 1
        except Exception as e:
            print(f"[ERROR] 处理文件时出现未预期的错误: {str(e)}")
            fail_count += 1
    
    print(f"\n{'='*60}")
    print(f"批量处理完成!")
    print(f"  成功提取FSM: {success_count}")
    print(f"  无FSM/跳过:  {no_fsm_count}")
    print(f"  处理失败:    {fail_count}")
    print(f"  总计:        {len(verilog_files)}")
    print(f"{'='*60}")
    
    return fail_count == 0


def main():
    parser = argparse.ArgumentParser(
        description="完整的FSM提取流水线：Yosys提取 -> KISS转DOT -> 状态名替换 -> 条件注释"
    )
    parser.add_argument("input_path", help="输入的Verilog源文件或包含.v文件的目录")
    parser.add_argument("--top", "-t", help="顶层模块名（默认与文件名相同，仅单文件模式有效）")
    parser.add_argument("--output-dir", "-o", help="输出目录（默认与输入文件同目录）")
    parser.add_argument("--timeout", type=int, default=60, help="Yosys超时时间（秒，默认60）")

    args = parser.parse_args()

    input_path = args.input_path
    
    # 判断是文件还是目录
    if os.path.isfile(input_path):
        # 单文件处理
        success = process_verilog_file(
            input_path,
            top_module=args.top,
            output_dir=args.output_dir,
            timeout=args.timeout
        )
    elif os.path.isdir(input_path):
        # 目录批量处理
        if args.top:
            print("[WARN] --top 参数在目录模式下无效，将使用文件名作为顶层模块名")
        success = process_directory(input_path, timeout=args.timeout)
    else:
        print(f"[ERROR] 路径不存在: {input_path}")
        return 1

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())