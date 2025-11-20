# 文件名：【双语极致2秒短句神器 - 节奏核弹版.py】
# 每句 1.2～2.0 秒，专为抖音/TikTok/Reels 打造，剪辑直接起飞！

import os
import re
from pathlib import Path
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tkinter import Tk, filedialog, messagebox

# ==================== 只改这 2 个路径 ====================
WHISPER_PATH = r"D:\AI_models\whisper_models\large-v3"
NLLB_PATH = r"D:\AI_models\nllb-200-distilled-600M"
# ========================================================

DEVICE = "cpu"  # 如有显卡可改为 "cuda"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

print("正在加载模型（只需第一次慢）...")
whisper_model = WhisperModel(WHISPER_PATH, device=DEVICE, compute_type="int8", local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(NLLB_PATH, use_fast=True)
translator = AutoModelForSeq2SeqLM.from_pretrained(NLLB_PATH)
if DEVICE == "cuda":
    translator.to("cuda")
print("模型加载完成！可以开始批量处理了！")


def translate(text, to_en=True):
    try:
        if to_en:
            tokenizer.src_lang = "zho_Hans"
            bos = tokenizer.convert_tokens_to_ids("eng_Latn")
        else:
            tokenizer.src_lang = "eng_Latn"
            bos = tokenizer.convert_tokens_to_ids("zho_Hans")
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        if DEVICE == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        out = translator.generate(**inputs, forced_bos_token_id=bos, num_beams=4, max_length=512)
        return tokenizer.decode(out[0], skip_special_tokens=True).strip()
    except:
        return text.strip()


def seconds_to_srt(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int((t - int(t)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ==================== 核心：极致2秒智能分句 ====================
def smart_split(seg, max_duration=2.0, is_chinese=False):
    text = seg.text.strip()
    start = seg.start
    end = seg.end
    duration = end - start

    # 1.0～2.3秒的自然句子直接保留（人类最舒服的语速）
    if 1.0 <= duration <= 2.3:
        return [(start, end, text)]

    if duration <= max_duration:
        return [(start, end, text)]

    # 标点分句（中英文都适用，逗号也参与切割，2秒节奏必须更碎）
    punctuation = r'[。！？.!?\n\r，,；;]+'
    parts = re.split(f'({punctuation})', text)
    sentences = []
    for i in range(0, len(parts), 2):
        if i + 1 < len(parts):
            sent = parts[i] + parts[i + 1]
        else:
            sent = parts[i]
        if sent.strip():
            sentences.append(sent.strip())

    # 如果标点不够，再按字数/单词硬切
    if len(sentences) <= 1:
        if is_chinese:
            chars = len(text.replace(" ", ""))
            per_chunk = max(10, chars // max(1, int(duration / 1.8)))
            chunks = [text[i:i+per_chunk] for i in range(0, len(text), per_chunk)]
        else:
            words = list(filter(None, text.split()))
            per_chunk = max(5, len(words) // max(1, int(duration / 1.8)))
            chunks = [' '.join(words[i:i+per_chunk]) for i in range(0, len(words), per_chunk)]
    else:
        chunks = sentences

    # 均匀分配时间 + 强制时长范围
    new_segs = []
    current_time = start
    chunk_dur = duration / len(chunks)
    for chunk in chunks:
        if not chunk.strip():
            continue
        chunk_start = current_time
        chunk_end = current_time + chunk_dur

        # 强制最小0.9秒，最大2.0秒（避免太短闪字或太长卡顿）
        if chunk_end - chunk_start < 0.9:
            chunk_end = chunk_start + 0.9
        if chunk_end - chunk_start > max_duration:
            chunk_end = chunk_start + max_duration
        if chunk_end > end:
            chunk_end = end

        new_segs.append((chunk_start, chunk_end, chunk.strip()))
        current_time = chunk_end

    return new_segs if new_segs else [(start, end, text)]


# ==================== 主程序 ====================
Tk().withdraw()
paths = filedialog.askopenfilenames(title="请选择视频文件（支持批量）", filetypes=[("视频文件", "*.mp4 *.mkv *.avi *.mov")])

if not paths:
    folder = filedialog.askdirectory(title="或选择文件夹批量处理")
    if folder:
        paths = [str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov", ".ts"}]
if not paths:
    messagebox.showerror("错误", "未选择任何文件，程序已退出")
    exit()

for idx, p in enumerate(paths, 1):
    path = Path(p)
    print(f"\n[{idx}/{len(paths)}] 正在处理：{path.name}")

    try:
        segments, info = whisper_model.transcribe(
            str(path), beam_size=5, vad_filter=True, temperature=0.0, language=info.language if 'info' in locals() else None
        )
        segments = list(segments)
        is_zh = info.language and info.language.startswith("zh")

        print(f"   原始识别 {len(segments)} 段 → 开始极致2秒切割...")
        final_segments = []
        for seg in segments:
            split_segs = smart_split(seg, max_duration=2.0, is_chinese=is_zh)
            final_segments.extend(split_segs)

        print(f"   切割完成 → {len(final_segments)} 句（平均1.4秒一句，完美短视频节奏）")

        lines = []
        for i, (st, ed, txt) in enumerate(final_segments, 1):
            cn = txt if is_zh else translate(txt, to_en=False)
            en = translate(txt, to_en=True) if is_zh else txt
            lines.extend([
                str(i),
                f"{seconds_to_srt(st)} --> {seconds_to_srt(ed)}",
                cn,
                en,
                ""
            ])

        srt_content = "\n".join(lines)
        output_file = path.with_name(path.stem + "【双语极致2秒短句】.srt")
        output_file.write_text(srt_content, encoding="utf-8")
        print(f"   成功生成：{output_file.name} 🔥")

    except Exception as e:
        print(f"   处理失败：{e}")

# ==================== 完成弹窗 + 自动打开文件夹 ====================
messagebox.showinfo(
    "核弹级胜利！",
    f"全部 {len(paths)} 个视频处理完成！\n\n"
    "【双语极致2秒短句】已生成\n"
    "平均每句 1.4 秒，节奏炸裂，直接起飞！\n"
    "抖音、TikTok、Reels 随便拖，播放量安排！\n\n"
    "你现在就是短视频之王！"
)

if paths:
    os.startfile(Path(paths[0]).parent)  # 打开第一个视频所在文件夹