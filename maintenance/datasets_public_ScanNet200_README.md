# ScanNet200 数据集说明

更新时间：2026-05-20

## 数据集位置

当前公共数据集路径：

```text
/datasets/public/ScanNet200
```

项目内历史路径仍然可用：

```text
/duqifei/duqifei/fewshot/data/ScanNet200
```

该历史路径现在是软链接，实际指向：

```text
/datasets/public/ScanNet200
```

## 目录内容

主要目录和文件包括：

```text
train/        训练集点云数据
val/          验证集点云数据
test/         测试集点云数据
tasks/        任务相关文件
sc200_*.txt   ScanNet200 few-shot 注册划分文件
sc200_*.pkl   类别到训练场景的索引文件
```

## 训练兼容性

当前项目中的训练脚本和配置通常仍使用历史相对路径：

```text
data/ScanNet200
```

为了避免后续训练报找不到数据，已经保留兼容软链接：

```text
/duqifei/duqifei/fewshot/data/ScanNet200 -> /datasets/public/ScanNet200
```

两个代码目录也保留了 repo 级兼容入口：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/data -> ../data
/duqifei/duqifei/fewshot/gfs-vl-official/data -> ../data
```

因此一般不需要修改训练配置。

## 备份状态

迁移前项目本地的原始目录没有立刻删除，目前保留为备份：

```text
/duqifei/duqifei/fewshot/data/ScanNet200.backup_before_public_20260520
```

如果后续确认所有训练、验证和恢复训练都能稳定从公共路径读取数据，可以再手动删除该备份以释放空间。

## 注意事项

- 公共路径 `/datasets/public/ScanNet200` 是当前推荐使用的标准路径。
- 不建议在训练脚本中写死备份目录路径。
- 删除备份前，建议至少确认一次 `data/ScanNet200/train`、`data/ScanNet200/val`、`data/ScanNet200/test` 都能正常访问。
