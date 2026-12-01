"""G1を前に少しだけ歩かせる（0.2m/sで2秒）。

実行の前に:
    - G1が立って歩ける状態になっていること
    - G1の前に人や物がないこと
    - スタッフが立ち会っていること

使い方:
    pixi run python scripts/walk_short.py -i <有線LANアダプタの名前>
"""
import argparse
import time
from pathlib import Path

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

parser = argparse.ArgumentParser(description="G1を前に少しだけ歩かせる")
parser.add_argument("-i", "--interface", required=True, help="有線LANアダプタの名前（例: Ethernet, en5, eth0）")
args = parser.parse_args()

# 通信の準備（プログラムの最初に1回だけ）
Path("/tmp").mkdir(exist_ok=True)
ChannelFactoryInitialize(0, args.interface)

# 歩行用のクライアントを作る
client = LocoClient()
client.SetTimeout(10.0)
client.Init()
time.sleep(1.0)

input("G1の前に人や物がないことを確かめて、Enterキーを押してください: ")

SPEED = 0.2    # 前に進む速さ（m/s）
SECONDS = 2.0  # 歩く時間（秒）

try:
    # Move() の命令は約1秒で切れるので、0.2秒ごとに送り直す
    start = time.time()
    while time.time() - start < SECONDS:
        client.Move(SPEED, 0.0, 0.0)
        time.sleep(0.2)
finally:
    # 途中でCtrl+Cを押しても、必ず止める命令を送る
    client.StopMove()
    print("止める命令を送りました")
