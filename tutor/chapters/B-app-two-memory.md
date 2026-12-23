# 付録 B RTX 50 系で動かすときの差分

- 本文: https://zenn.dev/bobtk/books/gpu-sensei-cutile-python/viewer/app-two-memory

## 節

- B.1 メモリが16 GBのGPUでのmini-infer
- B.2 メモリが8 GBのGPUで絞るトークン数
- B.3 パフォーマンスカウンタの権限設定

## 図

- 図B.1 入力のトークン数とGPUのメモリ使用量の最大（B.2 メモリが8 GBのGPUで絞るトークン数）

## コマンドと出力例

出力例はDGX Sparkのものです。時間や速さの値は環境で変わります。

### B.1 メモリが16 GBのGPUでのmini-infer

```bash
nvidia-smi
```

### B.3 パフォーマンスカウンタの権限設定

```bash
# 一般ユーザーにもパフォーマンスカウンタを使わせる設定を書く
echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" |
    sudo tee /etc/modprobe.d/nvidia-profiling.conf
# 起動時に読むファイル（initramfs）に設定を入れ直す
sudo update-initramfs -u -k all
# 再起動する
sudo reboot
```
