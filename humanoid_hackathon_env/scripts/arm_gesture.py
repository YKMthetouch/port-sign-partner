"""G1に腕の動作をさせる。

実行の前に:
    - G1の腕が届く範囲に人や物がないこと
    - スタッフが立ち会っていること

使い方:
    pixi run python scripts/arm_gesture.py -i <有線LANアダプタの名前> -a "high wave"

動作の名前は、--help で一覧を表示できます。
"""
import argparse
import time
from pathlib import Path

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map

# 動作のあとに腕がその形のまま残るもの。「release arm」で腕を戻す
HOLD_ACTIONS = ["shake hand", "high five", "hug", "heart", "right heart",
                "hands up", "x-ray", "right hand up", "reject"]

parser = argparse.ArgumentParser(description="G1に腕の動作をさせる")
parser.add_argument("-i", "--interface", required=True, help="有線LANアダプタの名前（例: Ethernet, en5, eth0）")
parser.add_argument("-a", "--action", default="high wave", choices=sorted(action_map), help="動作の名前")
args = parser.parse_args()

# 通信の準備（プログラムの最初に1回だけ）
Path("/tmp").mkdir(exist_ok=True)
ChannelFactoryInitialize(0, args.interface)

# 腕の動作用のクライアントを作る
client = G1ArmActionClient()
client.SetTimeout(10.0)
client.Init()
time.sleep(1.0)

input(f"「{args.action}」を実行します。腕の届く範囲に人や物がないことを確かめて、Enterキーを押してください: ")

code = client.ExecuteAction(action_map[args.action])
print("結果:", code)  # 0 なら成功

if code == 0 and args.action in HOLD_ACTIONS:
    time.sleep(2.0)
    code = client.ExecuteAction(action_map["release arm"])
    print("腕を戻す結果:", code)
