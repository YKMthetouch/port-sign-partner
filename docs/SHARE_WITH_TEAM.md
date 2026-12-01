# Discordでチームへ共有する

次のURLをDiscordへ貼るだけで、概要・ソース・導入手順にたどり着けます。

- リポジトリ： https://github.com/YKMthetouch/port-sign-partner
- 配布ファイル： https://github.com/YKMthetouch/port-sign-partner/releases/tag/v0.1.0-hackathon
- 開発ガイド： https://github.com/YKMthetouch/port-sign-partner/blob/main/docs/DEVELOPMENT.md

公開リポジトリですが、独自部分にはチーム内・非商用利用条件を付けています。チーム外の利用や商用利用を無制限に許すOSSではありません。許可するチームメンバーの範囲はYKMthetouchが管理してください。

## 貼り付け用の案内

> ハッカソン成果を共有しました。
> https://github.com/YKMthetouch/port-sign-partner
>
> READMEは概要・起動・操作、docs/DEVELOPMENT.mdは環境構築・開発・学習再開、AGENTS.mdはAIエージェント向けの引き継ぎです。音声・元モーション・学習結果・動画・発表資料はReleasesにあります。
>
> 独自部分は、許可されたチームメンバーによる非商用利用・改変・開発用です。販売・有償サービスなどの収益化やチーム外への再配布は、事前に相談してください。第三者のコード・モデル・音声は各利用条件に従ってください。

## AIエージェントへ最初に渡す指示の例

```text
このリポジトリの開発を再開してください。
私は管理者が許可したチームメンバーで、非商用の開発を行います。
まずLICENSE.md、AGENTS.md、README.md、HANDOVER.txt、docs/DEVELOPMENT.mdを読んでください。
Windowsの短い作業パスに取得し、tools/setup_workspace.ps1でAppとSimulationの分離環境を構築してください。
必要なRelease資産と姿勢モデルを取得・ハッシュ検証し、BuiltinのMockと物理シミュレーションを確認してください。
実機には接続・送信せず、カメラとマイクの開始は私に案内してください。
既存の学習成果を上書きせず、確認結果と未解決点を報告してから、次の変更を進めてください。
今回の変更内容：＜ここに目的を書く＞
```

GitHubの公開設定そのものが、他の寄与者や第三者から管理者への著作権譲渡になるわけではありません。寄与の権利を管理者へ統一する場合は当事者間で別途合意が必要です。[文化庁の説明](https://www.bunka.go.jp/chosakuken/keiyaku_manual/1_1_2.html)
