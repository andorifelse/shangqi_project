# v5.1
尚未暂存以备提交的变更：
  （使用 "git add/rm <文件>..." 更新要提交的内容）
  （使用 "git restore <文件>..." 丢弃工作区的改动）
        删除：     INSTALL.md
        修改：     README.md
        删除：     prompt.md
        删除：     scene.yaml
        删除：     scene_v0.yaml
        删除：     scene_v1.yaml

未跟踪的文件:
  （使用 "git add <文件>..." 以包含要提交的内容）
        docs/INSTALL.md
        docs/dev_log.md
        docs/prompt.md
        docs/项目进展_202610.md
        yaml/

# v5.2

- 修改相机生成图像的bug

位于分支 main
您的分支与上游分支 'origin/main' 一致。

尚未暂存以备提交的变更：
  （使用 "git add <文件>..." 更新要提交的内容）
  （使用 "git restore <文件>..." 丢弃工作区的改动）
        修改：     avm_sim_ws/src/scene_editor/scene_editor/editor.py
        修改：     avm_sim_ws/src/scene_editor/scene_editor/preview.py
        修改：     avm_sim_ws/src/scene_editor/scene_editor/ros_node.py
        修改：     docs/dev_log.md
        修改：     tests/test_editor.py
        修改：     tests/test_gpu_optional.py
        修改：     yaml/scene.yaml
        修改：     yaml/scene_v0.yaml
        修改：     yaml/scene_v1.yaml
        修改：     yaml/scene_v2.yaml
        修改：     yaml/scene_v3.yaml

未跟踪的文件:
  （使用 "git add <文件>..." 以包含要提交的内容）
        avm_sim_ws/src/scene_editor/scene_editor/remote_store.py
        docs/CAMERA_BUGFIX_20261014.md
        tests/test_preview.py
        tests/test_remote_store.py
        yaml/scene_v4.yaml

# v6

- 增加相机标定模块

# v7

- 将高斯标定板作为独立对象插入场景

# v8

- 将师弟的标定算法加到系统
- 将企业的场景加到系统

# v9

- 解决标定时间久的问题
- 修改了标定存在的问题，但是外参标定还是失败

# v10

- 标定已成功

# v11

- 标定结束后，对比真值和标定后的鸟瞰图

# v12

- UI 调整为中文

# v13

- 添加SCENE_YAML/scene_v7.yaml
- 调整了项目界面的错误提示，让它遇到 UnicodeDecodeError 时说明 PLY 被当作文本读取，并指出检查文件路径与加载入口。

# v14

- 添加SCENE_YAML/scene_v8.yaml(未对齐前的自制室外场景+极端天气)
- 添加SCENE_YAML/scene_v9.yaml（nuScenes室外场景）

# v15

- 添加SCENE_YAML/scene_v9.yaml（nuScenes室外场景,场景坐标未对齐）
- 添加SCENE_YAML/scene_v10.yaml（nuScenes室外场景_rain,场景坐标已对齐）
- 添加SCENE_YAML/scene_v11.yaml（nuScenes室外场景_fog,场景坐标已对齐）
- 添加SCENE_YAML/scene_v12.yaml（nuScenes室外场景_snow,场景坐标已对齐）

# v16

- 解决标定板不同视角渲染不全的问题

# v17

- 增加极端天气资产配置文件