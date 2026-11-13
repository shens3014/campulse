# CamPulse

纯前端、摄像头本地推理的生理信号面板：心率、眨眼、呼吸估计、RMSSD、压力/疲劳提示、表情氛围。

**研究原型，非医疗器械。** 画面不会上传；页面本身可托管在云端静态站。

- 在线：https://shens3014.github.io/campulse/
- 源码：https://github.com/shens3014/campulse

## 本地运行

```bash
cd web
python3 -m http.server 8787
# 打开 http://127.0.0.1:8787
```

需允许浏览器摄像头权限；首次会从 CDN 加载 MediaPipe WASM / Face Landmarker。
