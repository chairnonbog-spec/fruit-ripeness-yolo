#!/usr/bin/env python3
"""用 Playwright + 系统 Chrome 对 Gradio 界面做真实交互冒烟并截图。

流程：打开首页 -> 上传图片并检测 -> 视频检测 -> 本地模拟 IP Webcam MJPEG 流检测 -> 截图。
输出：
    docs/screenshots/01_gradio_home.png
    docs/screenshots/02_gradio_image_result.png
    docs/screenshots/03_gradio_video_result.png
    docs/screenshots/04_gradio_stream_result.png
    docs/screenshots/05_image_result_closeup.png
    docs/screenshots/walkthrough_frames/walk_*.png + captions.json
    docs/screenshots/capture_log.json

依赖（仅重新生成截图时需要）：pip install playwright；系统需有 Chrome/Chromium 可执行文件。
用法：
    python scripts/capture_screenshots.py                 # 自动启动 Gradio（默认 7860）并截图
    python scripts/capture_screenshots.py --url http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402

from src.utils import ensure_dir, now_iso, save_json  # noqa: E402

SHOT_DIR = ROOT / "docs" / "screenshots"
FRAMES_DIR = SHOT_DIR / "walkthrough_frames"


def _find_chrome() -> str | None:
    candidates = [
        os.environ.get("CHROME_PATH"),
        "/opt/google/chrome/chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    for c in candidates:
        if c and Path(c).exists() and Path(c).is_file():
            # 排除只接受 URL 的包装脚本
            try:
                head = Path(c).read_bytes()[:200]
                if head.startswith(b"#!") and b"trae-browser" in head:
                    continue
            except Exception:
                pass
            return c
    return None


def _wait_http(url: str, timeout: float = 120.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _save_screenshot(page, path: Path, full_page: bool = True) -> None:
    ensure_dir(path.parent)
    page.screenshot(path=str(path), full_page=full_page)
    print(f"  截图: {path.relative_to(ROOT)}", flush=True)


def _wait_text(page, text: str, timeout: float = 30000) -> None:
    page.get_by_text(text, exact=False).first.wait_for(state="visible", timeout=timeout)


def _upload_image(page, image_path: Path) -> None:
    """在图片检测标签页定位图片文件输入并上传。"""
    inputs = page.locator("input[type=file]")
    count = inputs.count()
    chosen = None
    for i in range(count):
        el = inputs.nth(i)
        accept = (el.get_attribute("accept") or "").lower()
        if "image" in accept or ".jpg" in accept or ".png" in accept or "jpeg" in accept:
            chosen = el
            break
    if chosen is None:
        # 退而求其次：当前可见标签页里的第一个文件输入
        for i in range(count):
            el = inputs.nth(i)
            if el.is_visible():
                chosen = el
                break
    if chosen is None and count > 0:
        chosen = inputs.first
    if chosen is None:
        raise RuntimeError("未找到图片上传 input[type=file]")
    chosen.set_input_files(str(image_path))
    # 等待预览图出现
    page.wait_for_timeout(1800)


def _click_tab(page, name: str) -> None:
    # 标签名可能包含 "/"（如「摄像头 / 手机视频流」），使用精确字符串匹配，避免正则解析问题
    tab = page.get_by_role("tab", name=name, exact=True)
    tab.first.click()
    page.wait_for_timeout(700)


def main() -> int:
    parser = argparse.ArgumentParser(description="Gradio 界面真实交互截图（Playwright）")
    parser.add_argument("--url", default=None, help="已运行的 Gradio 地址；不填则自动启动 scripts/app.py")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model", default=str(ROOT / "weights" / "best.pt"))
    parser.add_argument("--image", default=str(ROOT / "examples" / "demo_01.jpg"), help="用于上传检测的图片")
    parser.add_argument("--headed", action="store_true", help="显示浏览器窗口（调试用）")
    args = parser.parse_args()

    ensure_dir(SHOT_DIR)
    ensure_dir(FRAMES_DIR)
    # 清理旧的 walkthrough 帧，避免残留
    for old in FRAMES_DIR.glob("walk_*.png"):
        old.unlink(missing_ok=True)

    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 未安装 playwright：{exc}。请先 pip install playwright。")
        return 1
    chrome = _find_chrome()
    if not chrome:
        print("[错误] 未找到可用的 Chrome/Chromium 可执行文件，可设置环境变量 CHROME_PATH。")
        return 1

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[错误] 示例图片不存在: {image_path}，请先运行 python scripts/make_demo_assets.py")
        return 1

    server_proc = None
    url = args.url
    if not url:
        url = f"http://127.0.0.1:{args.port}"
        log_path = ensure_dir(ROOT / "outputs") / "gradio_capture.log"
        log_file = log_path.open("w", encoding="utf-8")
        print(f"[信息] 启动 Gradio 服务: {url}（日志 {log_path}）")
        server_proc = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "app.py"), "--host", "127.0.0.1", "--port", str(args.port), "--model", args.model],
            cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
        )
        if not _wait_http(url, timeout=150):
            print(f"[错误] Gradio 服务启动超时，请查看日志: {log_path}")
            try:
                os.killpg(os.getpgid(server_proc.pid), signal.SIGTERM)
            except Exception:
                pass
            return 1
        print("[信息] Gradio 服务已就绪")

    # 本地模拟 IP Webcam MJPEG 服务（复用冒烟脚本中的实现）
    mjpeg = None
    try:
        from smoke_test import _MJpegServer

        frames = []
        for p in sorted((ROOT / "examples").glob("demo_*.jpg"))[:4]:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(cv2.resize(img, (640, 480)))
        if not frames:
            frames = [cv2.resize(cv2.imread(str(image_path)), (640, 480))]
        mjpeg = _MJpegServer(frames, fps=8.0).start()
        print(f"[信息] 本地模拟 IP Webcam 流: {mjpeg.url}")
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 无法启动本地 MJPEG 服务（将跳过视频流截图）: {exc}")

    log: dict[str, Any] = {
        "captured_at": now_iso(),
        "url": url,
        "browser": chrome,
        "image_uploaded": str(image_path),
        "steps": [],
        "errors": [],
    }
    captions: dict[str, str] = {}

    def record(step: str, ok: bool, detail: str = "") -> None:
        log["steps"].append({"step": step, "ok": ok, "detail": detail, "time": now_iso()})
        print(f"[{'PASS' if ok else 'FAIL'}] {step} {detail}", flush=True)

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=chrome,
                headless=not args.headed,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                    "--autoplay-policy=no-user-gesture-required",
                    "--lang=zh-CN",
                ],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1, locale="zh-CN")
            page = context.new_page()
            page.set_default_timeout(30000)
            page.goto(url, wait_until="domcontentloaded", timeout=120000)
            _wait_text(page, "水果成熟度智能检测系统", timeout=60000)
            page.wait_for_timeout(2500)

            # 1) 首页
            _save_screenshot(page, SHOT_DIR / "01_gradio_home.png", full_page=True)
            _save_screenshot(page, FRAMES_DIR / "walk_01_home.png", full_page=False)
            captions["walk_01_home.png"] = "开场：水果成熟度智能检测系统，YOLOv8 检测与成熟度分级一体化"
            record("首页加载", True, page.title())

            # 2) 上传图片
            try:
                _upload_image(page, image_path)
                _save_screenshot(page, FRAMES_DIR / "walk_02_uploaded.png", full_page=False)
                captions["walk_02_uploaded.png"] = "上传待检测的水果图片（支持本地上传、粘贴与示例图片）"
                record("上传图片", True, image_path.name)
            except Exception as exc:  # noqa: BLE001
                log["errors"].append(f"upload_image: {exc}")
                record("上传图片", False, str(exc))

            # 3) 点击开始检测
            try:
                page.get_by_role("button", name="开始检测", exact=True).click()
                _wait_text(page, "检测总数", timeout=60000)
                page.wait_for_timeout(1800)
                stats_text = ""
                try:
                    stats_text = page.locator(".fr-stats").first.inner_text()
                except Exception:
                    pass
                log["image_result_stats"] = stats_text
                _save_screenshot(page, SHOT_DIR / "02_gradio_image_result.png", full_page=True)
                _save_screenshot(page, FRAMES_DIR / "walk_03_image_result.png", full_page=False)
                captions["walk_03_image_result.png"] = "点击开始检测：按成熟度着色画框，中文标签 + 置信度，实时统计 9 类数量"
                # 结果区域特写：截取右侧“检测结果 + 统计”所在列
                try:
                    closeup = page.locator(".fr-stats").first.locator("xpath=ancestor::div[contains(@class,'column')][1]")
                    closeup.screenshot(path=str(SHOT_DIR / "05_image_result_closeup.png"))
                    print("  截图: docs/screenshots/05_image_result_closeup.png", flush=True)
                except Exception as exc:  # noqa: BLE001
                    log["errors"].append(f"closeup: {exc}")
                record("图片检测", "检测总数" in stats_text or bool(stats_text), stats_text.replace("\n", " | ")[:160])
            except Exception as exc:  # noqa: BLE001
                log["errors"].append(f"image_detect: {exc}")
                record("图片检测", False, str(exc))

            # 4) 视频检测
            try:
                _click_tab(page, "视频检测")
                page.wait_for_timeout(1500)
                _save_screenshot(page, FRAMES_DIR / "walk_04_video_tab.png", full_page=False)
                captions["walk_04_video_tab.png"] = "视频检测：上传视频或直接使用预置示例视频"
                # 显式上传示例视频，确保输入框有视频（即使已有预置值也重新上传）
                demo_video = ROOT / "examples" / "demo_video.mp4"
                video_inputs = page.locator("input[type=file]")
                video_input = None
                for i in range(video_inputs.count()):
                    acc = (video_inputs.nth(i).get_attribute("accept") or "").lower()
                    if "video" in acc or ".mp4" in acc:
                        video_input = video_inputs.nth(i)
                        break
                if demo_video.exists() and video_input is not None:
                    video_input.set_input_files(str(demo_video))
                    page.wait_for_timeout(2500)
                page.get_by_role("button", name="开始视频检测", exact=True).click()
                _wait_text(page, "处理完成", timeout=240000)
                page.wait_for_timeout(2000)
                # 让结果视频显示到第 1 秒画面
                try:
                    page.evaluate(
                        """() => {
                            const vids = Array.from(document.querySelectorAll('video'));
                            for (const v of vids) {
                                try { v.muted = true; v.currentTime = Math.max(0, (v.duration || 1.0) - 0.15); v.pause(); } catch (e) {}
                            }
                        }"""
                    )
                    page.wait_for_timeout(1200)
                except Exception:
                    pass
                info_text = ""
                try:
                    info_text = page.get_by_text("处理完成", exact=False).first.inner_text()
                except Exception:
                    pass
                log["video_result_info"] = info_text
                _save_screenshot(page, SHOT_DIR / "03_gradio_video_result.png", full_page=True)
                _save_screenshot(page, FRAMES_DIR / "walk_05_video_result.png", full_page=False)
                captions["walk_05_video_result.png"] = "视频逐帧检测完成：输出带标注视频与末帧统计（H.264）"
                record("视频检测", True, info_text.replace("\n", " ")[:180])
            except Exception as exc:  # noqa: BLE001
                log["errors"].append(f"video_detect: {exc}")
                record("视频检测", False, str(exc))
                try:
                    _save_screenshot(page, SHOT_DIR / "03_gradio_video_result.png", full_page=True)
                except Exception:
                    pass

            # 5) 视频流检测（模拟手机 IP Webcam MJPEG）
            if mjpeg is not None:
                try:
                    _click_tab(page, "摄像头 / 手机视频流")
                    page.wait_for_timeout(800)
                    inner_tab = page.get_by_role("tab", name="手机 IP Webcam / RTSP", exact=True)
                    if inner_tab.count() > 0:
                        inner_tab.first.click()
                        page.wait_for_timeout(600)
                    box = page.get_by_label(re.compile("IP Webcam / RTSP URL")).first
                    box.fill(mjpeg.url)
                    page.wait_for_timeout(300)
                    page.get_by_role("button", name="开始拉流检测", exact=True).click()
                    _wait_text(page, "实时检测中", timeout=60000)
                    page.wait_for_timeout(2600)
                    status_text = ""
                    try:
                        status_text = page.get_by_text("实时检测中", exact=False).first.inner_text()
                    except Exception:
                        pass
                    log["stream_status"] = status_text
                    _save_screenshot(page, SHOT_DIR / "04_gradio_stream_result.png", full_page=True)
                    _save_screenshot(page, FRAMES_DIR / "walk_06_stream_result.png", full_page=False)
                    captions["walk_06_stream_result.png"] = "手机 IP Webcam / RTSP 实时视频流检测：实时画框与数量统计"
                    record("视频流检测", True, status_text[:120])
                    try:
                        page.get_by_role("button", name="停止拉流", exact=True).click()
                        page.wait_for_timeout(1000)
                        log["stream_stop_text"] = page.get_by_text("已请求停止拉流", exact=False).first.inner_text()
                    except Exception as exc:  # noqa: BLE001
                        log["errors"].append(f"stop_stream: {exc}")
                except Exception as exc:  # noqa: BLE001
                    log["errors"].append(f"stream_detect: {exc}")
                    record("视频流检测", False, str(exc))
                    try:
                        _save_screenshot(page, SHOT_DIR / "04_gradio_stream_result.png", full_page=True)
                    except Exception:
                        pass

            context.close()
            browser.close()
    finally:
        if mjpeg is not None:
            mjpeg.stop()
        if server_proc is not None:
            try:
                os.killpg(os.getpgid(server_proc.pid), signal.SIGTERM)
                server_proc.wait(timeout=10)
            except Exception:
                try:
                    server_proc.kill()
                except Exception:
                    pass

    save_json(captions, FRAMES_DIR / "captions.json")
    log["screenshots"] = sorted(str(p.relative_to(ROOT)) for p in SHOT_DIR.glob("*.png"))
    log["walkthrough_frames"] = sorted(str(p.relative_to(ROOT)) for p in FRAMES_DIR.glob("walk_*.png"))
    save_json(log, SHOT_DIR / "capture_log.json")
    ok_count = sum(1 for s in log["steps"] if s["ok"])
    print("-" * 64)
    print(f"截图完成: {ok_count}/{len(log['steps'])} 步通过，截图 {len(log['screenshots'])} 张")
    if log["errors"]:
        print("非致命问题:", log["errors"])
    return 0 if ok_count == len(log["steps"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
