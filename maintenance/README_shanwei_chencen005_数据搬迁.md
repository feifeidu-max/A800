# shanwei 搬迁数据到 `/chencen005` 操作手册

更新时间：2026-07-13

## 1. 当前状态

`shanwei` 账户信息：

```text
uid=1002(shanwei)
gid=1002(shanwei)
```

共享盘：

```text
/chencen005
类型：GPFS
容量：约 558T
可用：约 349T
```

当前 `/chencen005` 是 `700` 权限，只有 root 能穿越。GPFS 当前不支持直接使用 `setfacl` 给单个用户授权。

## 2. 授权方案

### 方案 A：共享盘根目录允许穿越

该方案最简单：所有用户可以穿越 `/chencen005`，但不能列出根目录内容；`shanwei` 的实际目录仍只归他自己所有。

root 执行：

```bash
install -d -o shanwei -g shanwei -m 750 \
  /chencen005/server_management/shanwei
chmod 711 /chencen005
```

说明：`711` 会扩大共享盘根目录的穿越权限。执行前必须由服务器管理员确认接受这个权限范围。

### 方案 B：只给 shanwei 提供个人挂载入口

如果不希望修改 `/chencen005` 根目录权限，建议由管理员将个人目录 bind mount 到 `shanwei` 的 home 下。先确认 home：

```bash
getent passwd shanwei
```

假设 home 为 `/shanwei/shanwei`，root 执行：

```bash
install -d -o shanwei -g shanwei -m 750 \
  /chencen005/server_management/shanwei
install -d -o shanwei -g shanwei -m 750 \
  /shanwei/shanwei/chencen005
mount --bind \
  /chencen005/server_management/shanwei \
  /shanwei/shanwei/chencen005
```

然后让 `shanwei` 使用：

```text
~/chencen005
```

注意：bind mount 通常只对当前容器/系统生命周期有效。若需要重启后仍存在，应由管理员按服务器的挂载管理规范配置持久化，不要随意直接改 `/etc/fstab`。

## 3. shanwei 搬迁数据

授权入口生效后，`shanwei` 不需要 root，直接在自己的账号下执行。假设目标入口是 `~/chencen005`：

```bash
SRC=/原数据目录
DST=$HOME/chencen005/项目名称

mkdir -p "$DST"
rsync -a --partial --append-verify --human-readable --info=progress2 \
  "$SRC/" "$DST/"
```

如果是从服务器上的旧目录搬迁，示例：

```bash
SRC=/shanwei/shanwei/old_project
DST=/shanwei/shanwei/chencen005/old_project

mkdir -p "$DST"
rsync -a --partial --append-verify --human-readable --info=progress2 \
  "$SRC/" "$DST/"
```

网络中断后，重复执行同一条 `rsync` 命令即可续传。不要使用 `mv` 或 `rm`，确认校验完成前保留源数据。

## 4. 搬迁后校验

先比较目录大小：

```bash
du -sh "$SRC" "$DST"
```

对重要文件校验 SHA-256：

```bash
sha256sum "$SRC/重要文件" "$DST/重要文件"
```

或者执行 rsync 预演，确认没有待同步内容：

```bash
rsync -a --dry-run --itemize-changes "$SRC/" "$DST/"
```

输出为空或只有预期差异后，再考虑清理源目录。

## 5. 管理员验收

root 可执行：

```bash
ls -ld /chencen005 \
  /chencen005/server_management \
  /chencen005/server_management/shanwei

su -s /bin/bash - shanwei -c \
  'id; test -r "$HOME/chencen005" && test -w "$HOME/chencen005" && echo SHANWEI_ACCESS_OK'
```

不要把 root 密码或跳板机密码写入脚本、README、命令历史或 rsync 参数。

## 6. 新用户自动创建目录

当前服务器已安装 SSH PAM 自动 provisioning：

```text
脚本：/usr/local/sbin/chencen005-provision-user
持久副本：/chencen005/server_management/chencen005-provision-user.sh
配置：/etc/pam.d/sshd
```

新建的登录用户第一次通过 SSH 建立 session 时，脚本会自动创建：

```text
/chencen005/users/<用户名>
```

目录权限为 `700`，属主和属组为该用户。脚本只处理 UID >= 1000 的普通登录用户，不处理 root、系统用户或非法用户名。

管理员检查：

```bash
grep -n 'chencen005\|pam_exec' /etc/pam.d/sshd
ls -l /usr/local/sbin/chencen005-provision-user
sshd -t
```

如果需要回滚 PAM 配置，先保留当前配置，再恢复安装时生成的备份文件：

```bash
cp -p /etc/pam.d/sshd /etc/pam.d/sshd.before-rollback
cp -p /etc/pam.d/sshd.bak.chencen005_20260713_143519 /etc/pam.d/sshd
sshd -t
```

注意：当前 A800 是容器环境。若容器被重新创建，`/etc/pam.d/sshd` 和 `/usr/local/sbin/` 下的配置可能恢复默认；持久副本保存在 `/chencen005/server_management/`，重建后需要由管理员重新安装该钩子。
