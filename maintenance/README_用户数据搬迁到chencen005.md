# 用户数据搬迁到 `/chencen005` 手册

每个用户只能访问自己的目录：`/chencen005/users/<用户名>`。

例如 `shanwei` 使用：`/chencen005/users/shanwei`。

## 1. 确认个人目录

```bash
whoami
USER=$(id -un)
DST="/chencen005/users/$USER"
echo "USER=$USER"
echo "DST=$DST"
ls -ld "$DST"
df -hT "$DST"
```

如果目录不存在或出现 `Permission denied`，不要自行修改权限，联系管理员并提供：

```bash
id
echo "$DST"
ls -ld /chencen005 /chencen005/users "$DST"
```

## 2. 测试写入权限

```bash
touch "$DST/.permission_test" && rm -f "$DST/.permission_test"
echo "写入权限正常"
```

## 3. 使用 rsync 搬迁

替换下面的源目录和项目名称：

```bash
USER=$(id -un)
SRC=/你的原数据目录
DST="/chencen005/users/$USER/项目名称"

mkdir -p "$DST"
rsync -aH --partial --human-readable --info=progress2 \
  "$SRC/" "$DST/"
```

源目录后的 `/` 表示复制目录中的内容；网络中断后重复执行同一条命令即可继续搬迁。

## 4. 大文件续传

源文件已经生成完毕、不再变化时，可使用：

```bash
rsync -aH --partial --append-verify --human-readable --info=progress2 \
  "$SRC/" "$DST/"
```

训练仍在写入的文件不要使用 `--append-verify`，等文件稳定后再传。

## 5. 搬迁后检查

检查目录大小：

```bash
du -sh "$SRC" "$DST"
```

检查文件数量：

```bash
find "$SRC" -type f | wc -l
find "$DST" -type f | wc -l
```

检查重要文件 SHA-256：

```bash
sha256sum "$SRC/文件名" "$DST/文件名"
```

同一个文件的两个 SHA-256 值必须一致。也可以用 rsync 预演检查遗漏：

```bash
rsync -aHn --itemize-changes "$SRC/" "$DST/"
```

如果没有输出，通常表示两边已经一致；有输出时先查看差异，不要直接删除源数据。

## 6. 清理源数据

只有在 rsync 预演无差异、重要文件校验一致、没有程序使用源目录，且源目录属于你本人时，才考虑清理。

建议先改名观察：

```bash
mv -- "$SRC" "${SRC}.migrated_$(date +%Y%m%d)"
```

确认无问题后再删除：

```bash
rm -rf -- "${SRC}.migrated_$(date +%Y%m%d)"
```

不确定时不要删除，联系管理员确认。

## 7. 常见问题

### `Permission denied`

不要执行 `chmod 777`、`chown` 或 `sudo rm`。先检查：

```bash
id
USER=$(id -un)
ls -ld /chencen005 /chencen005/users "/chencen005/users/$USER"
```

### 传输中断

重新执行原来的 `rsync` 命令即可。不要同时启动多个 rsync 复制同一个目标目录。

### 空间不足

```bash
df -hT "/chencen005/users/$USER"
du -xhd1 "/chencen005/users/$USER" 2>/dev/null | sort -hr | head -n 30
```

只清理自己的旧数据，不要删除其他用户目录或共享系统目录。
