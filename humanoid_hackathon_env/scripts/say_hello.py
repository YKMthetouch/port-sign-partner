"""G1に英語で話させる。体は動きません。

使い方:
    pixi run python scripts/say_hello.py -i <有線LANアダプタの名前>
"""
import argparse
import time
from pathlib import Path

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

parser = argparse.ArgumentParser(description="G1に英語で話させる")
parser.add_argument("-i", "--interface", required=True, help="有線LANアダプタの名前（例: Ethernet, en5, eth0）")
args = parser.parse_args()

# 通信の準備（プログラムの最初に1回だけ）
Path("/tmp").mkdir(exist_ok=True)            # 通信の記録用フォルダを用意する
ChannelFactoryInitialize(0, args.interface)  # 0 はDDSのドメインID。変えない

# 音声用のクライアントを作る
client = AudioClient()
client.SetTimeout(10.0)
client.Init()
time.sleep(1.0)                              # G1とつながるのを少し待つ

client.SetVolume(100)                        # 音量（0〜100）
code = client.TtsMaker("Hello, I am G1.", 1)  # 2つ目の引数は話者ID。1は英語
print("結果:", code)                          # 0 なら成功
