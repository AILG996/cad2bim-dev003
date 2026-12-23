from pathlib import Path

p = Path("初赛打通交付_20261223.md")
t = p.read_text(encoding="utf-8")

sec = """

---

# 六、本轮收尾结论（20:00–20:25）

## 6.1 空白带分区：已移植 + 已修性能，但**验证后决定不接入主流程**

用 `ezdxf.bbox.CachedContext` 批量取块尺寸后，性能问题解决了（原超时 → 3–15s）。
但在真实 10 题上的分区质量不行：

| 题 | 空白带分区结果 | 现有（标题驱动）结果 | 判定 |
|---|---|---|---|
| 002 | **1 个 1401×197m 巨块** | 4 视图（正确） | 会搞坏现有结果 |
| 001 | 3 个（含一个 745×483m） | 5 视图（正确，八类齐全） | 会搞坏现有结果 |
| 005 | **0 个区域** | 5 视图 | 无贡献 |
| 010 | 1 个 791×1206m | 1 视图 | 无改善 |
| 004 | 15 个碎片（含 17×5m 小块） | 5 视图 | 噪声更多 |

原因：原方法依赖"两半都像平面图"的闸门，但**施工图里的图签带、设计说明带本身也满足
plan-like**（有大量闭合轮廓与长线），所以切不开也判不对。

结论：`detect_sheet_regions()` **保留为研究工具**（可用于观察图纸分区结构），
**不接进 `detect_floor_plan_views`**。接入会把 001/002 这些已经正确的结果做坏，
净收益为负。这是实测否决，不是没做完。

## 6.2 010 根因确认：不是参数问题，需要人工 + 新数据通路

`architecture.dxf` 全图只有 **130 个可用轴网点**（19 条 ≥2m 轴线 + 111 个轴号圆），
却散布在 **726 × 285m** 的范围内——即每个楼层图名窗口内平均只有 6 个点，
另一批图名窗口内是 **0 个**。轴线之所以这么少，是因为轴网几何被画在
天正 **`ACAD_PROXY_OBJECT`** 里（该图充斥此类对象），ezdxf 取不到其几何。

更要紧的是：**该图纸包含多栋重复图名**——
第一组 `B1/F1/F2/F3/F7`（x≈−153..−122）、第二组 `B1/F1/F2/F3/F8`（x≈−4..25）、
第三组 `F1/F2`（x≈147），而题规只说"本子项"，没有指明是哪一栋。
**选错栋会导致整题坐标系全错**，这必须有人开 CAD 对照题目确认，不能靠规则猜。

建议解法（下一步）：
1. 用 **111 个轴号圆的位置 + 其属性轴号文字**重建轴网（不依赖代理对象里的轴线），
   再按题规 `axis_spacings` 做序列匹配来判定"哪一栋是本子项"；
2. 若轴号文字也在代理对象内，则需引入能读天正代理对象的路径（ODA/专用转换）。

## 6.3 GitHub 协作权限状态

Caesar 已于 19:29 向 **AILG996** 发出仓库协作邀请（invitation id 353451995，
出现在 `user/repository_invitations` 列表里）。但：

- `POST /user/repository_invitations/{id}` 返回 **404**（带 `X-GitHub-Api-Version`
  与 `Accept: application/vnd.github+json` 的原生调用同样 404）——
  GitHub 对该操作要求网页会话确认，OAuth token 即使有 `repo` scope 也不放行。
- 因此当前权限仍是 `pull:true / push:false`，尚不能直推主仓分支。
- agent 浏览器无 GitHub 登录态（`/invitations` 页面返回 404 且检测到未登录）。

**交付不受影响**：改动已通过 fork 分支 `AILG996:my/prelim-adapt` + 主仓
**PR #2**（OPEN，base = `codex/p25-p27-updates`）提交，Caesar 有 admin 可直接 merge。
等邀请在网页被接受后，可改为直推主仓分支，省掉跨仓 PR 这一步。

"""

p.write_text(t.rstrip() + sec, encoding="utf-8")
print("final section added, lines:", p.read_text(encoding="utf-8").count("\n"))
