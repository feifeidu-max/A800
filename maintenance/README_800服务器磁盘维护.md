# 800 服务器磁盘维护手册

更新时间：2026-07-13  
适用别名：`800`（内网直连）、`a800`（外网经跳板机）

## 1. SSH 连接方式

已修改本机 `C:\Users\feifei\.ssh\config`：

```text
ssh 800     # 内网环境：保留原链路 10.32.139.155:8222，不经过跳板机
ssh a800    # 外网环境：经跳板机连接 172.16.34.42:30418
```

检查解析是否正确：

```powershell
ssh -G 800  | Select-String '^(hostname|user|port|proxyjump|connectionattempts|serveralive) '
ssh -G a800 | Select-String '^(hostname|user|port|proxyjump|connectionattempts|serveralive) '
```

配置了连接重试、保活和超时。跳板机网络不稳定时，优先使用下面的多轮重试函数。

## 2. 多轮执行/轮询函数（PowerShell）

每次只读查询最多重试 5 轮；单轮失败不会误判为服务器命令失败。

```powershell
function Invoke-A800ReadOnly {
    param(
        [Parameter(Mandatory=$true)][string]$Command,
        [int]$MaxAttempts = 5,
        [int]$DelaySeconds = 5
    )

    for ($i = 1; $i -le $MaxAttempts; $i++) {
        Write-Host "=== attempt $i/$MaxAttempts ==="
        $out = & ssh -o BatchMode=yes -o ConnectionAttempts=1 -o ConnectTimeout=15 a800 $Command 2>&1
        $rc = $LASTEXITCODE
        $out
        if ($rc -eq 0) { return }
        if ($i -lt $MaxAttempts) { Start-Sleep -Seconds $DelaySeconds }
    }
    throw "a800 连续 $MaxAttempts 轮未连接成功"
}
```

使用示例：

```powershell
Invoke-A800ReadOnly 'hostname; date; uptime'
Invoke-A800ReadOnly 'df -hT; df -ih'
```

## 3. 查看磁盘总体占用

先看文件系统，不要直接删除文件：

```powershell
Invoke-A800ReadOnly 'df -hT; echo "--- inode ---"; df -ih'
```

重点关注：

- `Use%` 达到 80%：开始整理；达到 90%：暂停产生大量新结果的任务并清理。
- `Avail` 很小但 `df` 与 `du` 不一致：优先检查“已删除但仍被进程打开”的文件。
- inode 使用率过高：通常是大量小日志/缓存文件，不是少数大文件。

## 4. 查看大目录和大文件

当前项目约定目录为 `/duqifei/duqifei/fewshot`。以下命令全部只读：

```powershell
# 顶层目录，按占用从大到小
Invoke-A800ReadOnly 'du -xhd1 /duqifei/duqifei 2>/dev/null | sort -hr | head -n 40'

# fewshot 项目内部
Invoke-A800ReadOnly 'du -xhd1 /duqifei/duqifei/fewshot 2>/dev/null | sort -hr | head -n 40'

# 常见大文件：checkpoint、权重、压缩包、数据文件
Invoke-A800ReadOnly 'find /duqifei/duqifei -xdev -type f -size +1G -printf "%s\t%p\n" 2>/dev/null | sort -nr | head -n 100 | numfmt --field=1 --to=iec --suffix=B'

# 训练日志单独统计
Invoke-A800ReadOnly 'find /duqifei/duqifei/fewshot -xdev -type f \( -name "*.log" -o -name "*.out" \) -printf "%s\t%p\n" 2>/dev/null | sort -nr | head -n 100 | numfmt --field=1 --to=iec --suffix=B'
```

如果 `numfmt` 不存在，去掉最后的 `| numfmt ...`，第一列仍是字节数。

### 4.1 直接列出文件大小

重要：`Invoke-A800ReadOnly` 是本机 Windows PowerShell 函数，不是服务器上的 Linux 命令。如果当前提示符是 `duqifei@...$`，说明你已经在服务器里，请直接执行下面的 Linux 命令。

在已登录的远端 Linux shell 中，查看前 200 个最大文件：

```bash
find /duqifei/duqifei/fewshot -xdev -type f -printf '%s\t%p\n' 2>/dev/null | sort -nr | head -n 200 | numfmt --field=1 --to=iec --suffix=B
```

在本机 Windows PowerShell 中直接执行同一条远端命令：

```powershell
$remote = @'
find /duqifei/duqifei/fewshot -xdev -type f -printf '%s\t%p\n' 2>/dev/null | sort -nr | head -n 200 | numfmt --field=1 --to=iec --suffix=B
'@
ssh a800 $remote
```

查看目录和文件混合后的前 200 个最大项（本机 PowerShell）：

```powershell
Invoke-A800ReadOnly 'du -ahx /duqifei/duqifei/fewshot 2>/dev/null | sort -hr | head -n 200'
```

只看文件，并按文件大小从大到小列出前 200 个（本机 PowerShell，已定义函数后）：

```powershell
Invoke-A800ReadOnly 'find /duqifei/duqifei/fewshot -xdev -type f -printf "%s\t%p\n" 2>/dev/null | sort -nr | head -n 200 | numfmt --field=1 --to=iec --suffix=B'
```

如果要列出全部文件，不建议直接刷屏，先保存成 TSV 文件：

```powershell
Invoke-A800ReadOnly 'out=~/fewshot_file_sizes_$(date +%Y%m%d_%H%M%S).tsv; find /duqifei/duqifei/fewshot -xdev -type f -printf "%s\t%p\n" 2>/dev/null | sort -nr > "$out"; echo "$out"; wc -l "$out"; head -n 50 "$out" | numfmt --field=1 --to=iec --suffix=B'
```

只看某一类文件，例如 checkpoint、压缩包或日志：

```powershell
Invoke-A800ReadOnly 'find /duqifei/duqifei/fewshot -xdev -type f \( -name "*.pth" -o -name "*.pt" -o -name "*.tar" -o -name "*.tar.gz" -o -name "*.log" \) -printf "%s\t%p\n" 2>/dev/null | sort -nr | head -n 200 | numfmt --field=1 --to=iec --suffix=B'
```

参数含义：`-x` 不跨文件系统，`-a` 包含文件，`-h` 使用可读单位，`sort -hr` 按可读单位排序，`find -printf "%s\t%p"` 输出“字节数 + 路径”。

## 5. 检查“删除了但空间没释放”

```powershell
Invoke-A800ReadOnly 'command -v lsof >/dev/null && lsof +L1 2>/dev/null | head -n 80 || echo "lsof 未安装"'
```

发现大文件后，先看进程和路径，再重启对应任务或日志进程；不要直接杀未知 PID。

## 6. 安全清理顺序

推荐顺序：

1. 停止或确认相关训练任务已经结束。
2. 记录待清理路径、大小、最后修改时间。
3. 把需要保留的 checkpoint/结果转移到归档盘或本地。
4. 只删除明确确认的临时目录、失败实验目录和旧日志。
5. 删除后再次执行 `df -hT` 和对应目录 `du`。

常见可考虑对象（必须先确认）：

```text
旧的失败实验目录
已归档的重复 checkpoint
过期的 *.log / *.out
缓存目录、临时解压目录
```

不要未经确认删除：`data/`、`pretrain_weights/`、正在运行实验的 `exp/`、唯一 checkpoint、结果汇总文件。

删除前先列出候选：

```powershell
Invoke-A800ReadOnly 'find /duqifei/duqifei/fewshot -xdev -type f -name "*.log" -mtime +30 -printf "%TY-%Tm-%Td %s %p\n" 2>/dev/null | sort -k2nr | head -n 100'
```

确认后才执行删除，并建议先移动到回收目录而不是 `rm -rf`：

```bash
mkdir -p ~/trash_disk_$(date +%Y%m%d)
mv -- /明确确认的文件 ~/trash_disk_$(date +%Y%m%d)/
```

## 7. 有副作用命令的重试原则

网络断开时，不能仅凭本地报错判断远端命令是否执行过：

- 如果失败发生在 `banner exchange`、认证或进入 shell 之前，通常可以重试。
- 如果已经看到远端输出、PID 或任务启动信息，不要盲目重复提交；先用 `pgrep`、日志、输出文件或状态文件轮询确认。
- 启动训练、删除文件、移动目录等命令尽量做成幂等操作，并在远端写入 PID/完成标记。

例如提交长任务后只轮询，不重复启动：

```powershell
1..5 | ForEach-Object {
    Invoke-A800ReadOnly 'pgrep -af "训练脚本关键字" || true; tail -n 5 /路径/到/train.log'
    if ($_ -lt 5) { Start-Sleep -Seconds 20 }
}
```

## 8. 本次检查结果

2026-07-13 已通过 `ssh a800` 多轮验证并完成只读审计：

- 根文件系统：2.0T 总量，1.5T 已用，587G 可用，使用率 72%。
- inode 使用率：3%，暂不存在 inode 耗尽问题。
- `/duqifei/duqifei`：约 170G；其中 `fewshot/` 约 149G。
- `fewshot/` 主要占用：`data/` 76G、`gfs-vl-rcpl-incremental-exp/` 34G、`REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/` 11G、`HOP3D/` 9.8G、`HOP3D_equalcompute_libra_hop_s200k5_20260712_v1/` 7.7G。
- 最大文件：`data/ScanNetpp.tar.gz` 22G；其次为 `data/ScanNet200.tar.gz` 5.6G、必需 checkpoint 归档 5.2G。
- 发现两个已删除但仍被 `ckg_serve` 进程占用的文件，当前规模约 1.3MB，不是主要空间来源。
- `ScanNetpp.tar.gz` 和 `ScanNet200.tar.gz` 已复制到共享存储：`/chencen005/server_management/duqifei_fewshot_data/`。
- 两个目标文件与源文件的 SHA-256 已一致；源文件仍保留在 `fewshot/data/`，未删除。

连接故障原因：`10.32.139.155:8222` 是原有内网链路，不能从当前外网跳板机访问；外网入口应使用 `172.16.34.42:30418`。当前已分别配置：`ssh 800` 保留内网链路，`ssh a800` 经跳板机连接外网入口。

## 9. root 登录与提权

密码不写入脚本、SSH 配置或 README，执行命令时按提示交互式输入。

### 9.1 外网直接登录 root

在本机 Windows PowerShell 中执行，先输入跳板机密码，再输入 A800 root 密码：

```powershell
ssh -tt -o PreferredAuthentications=password -o PubkeyAuthentication=no `
  -o "ProxyCommand=ssh -p 4131 pazhoulab@120.77.69.59 -W %h:%p" `
  -p 30418 root@172.16.34.42
```

登录后先确认身份，防止把普通用户命令当成 root 命令：

```bash
whoami
id
hostname
```

预期 `whoami` 输出：

```text
root
```

### 9.2 已经登录 duqifei 时提权

如果当前提示符是 `duqifei@...$`，可执行：

```bash
su -
```

然后交互式输入 root 密码。确认：

```bash
whoami
```

当前环境不保证 `duqifei` 具备 sudo 免密权限；`sudo -n` 失败时不要反复尝试，直接使用 root SSH 或 `su -`。

## 10. 共享盘与大文件传输

当前共享盘：

```text
/chencen005
类型：GPFS
总量：约 558T
可用：约 349T
```

当前归档目录：

```text
/chencen005/server_management/duqifei_fewshot_data
```

检查挂载和空间：

```bash
df -hT / /chencen005
df -ih / /chencen005
ls -ld /chencen005 /chencen005/server_management /chencen005/server_management/duqifei_fewshot_data
```

注意：GPFS 根目录 `/chencen005` 不支持当前容器的 `setfacl` 操作，不要执行：

```bash
setfacl -m u:duqifei:--x /chencen005
```

应使用已有的 `/chencen005/server_management/`，在其下创建归属 `duqifei` 的专用目录。

### 10.1 安全复制两个数据压缩包

以下命令需要在 root shell 中执行。使用 `rsync` 支持断点续传；重复执行不会删除源文件：

```bash
SRC=/duqifei/duqifei/fewshot/data
DST=/chencen005/server_management/duqifei_fewshot_data

install -d -o duqifei -g duqifei -m 750 "$DST"
rsync -a --partial --append-verify --human-readable --info=progress2 \
  "$SRC/ScanNetpp.tar.gz" \
  "$SRC/ScanNet200.tar.gz" \
  "$DST/"

chown duqifei:duqifei "$DST/ScanNetpp.tar.gz" "$DST/ScanNet200.tar.gz"
```

如果网络或终端中断，重新执行同一条 `rsync` 命令即可续传。不要使用 `rm` 或 `--remove-source-files`。

### 10.2 传输后校验

先比较大小：

```bash
stat -c '%s %n' \
  "$SRC/ScanNetpp.tar.gz" "$DST/ScanNetpp.tar.gz" \
  "$SRC/ScanNet200.tar.gz" "$DST/ScanNet200.tar.gz"
```

再比较 SHA-256：

```bash
for f in ScanNetpp.tar.gz ScanNet200.tar.gz; do
  echo "=== $f ==="
  sha256sum "$SRC/$f" "$DST/$f"
done
```

同一文件的源端和目标端哈希必须完全一致。也可以生成目标端校验清单：

```bash
cd "$DST"
sha256sum ScanNetpp.tar.gz ScanNet200.tar.gz > SHA256SUMS
sha256sum -c SHA256SUMS
```

确认目标文件可由普通用户读取：

```bash
su -s /bin/bash - duqifei -c \
  "ls -lh '$DST'; test -r '$DST/ScanNetpp.tar.gz' && test -r '$DST/ScanNet200.tar.gz' && echo USER_READ_OK"
```

只有在大小、SHA-256 和 `USER_READ_OK` 都通过后，才可以考虑清理源文件；默认保留源文件。

## 11. 接手时的最短操作流程

```text
1. 外网登录：使用第 9.1 节 root SSH 命令。
2. 确认：whoami、df -hT / /chencen005。
3. 查看源文件：stat -c '%s %n' /duqifei/duqifei/fewshot/data/*.tar.gz。
4. 复制：执行第 10.1 节 rsync。
5. 校验：执行第 10.2 节大小和 SHA-256 检查。
6. 源文件默认不删，先保留一段时间观察任务是否仍依赖原路径。
```

## 12. 按用户查看 2TB 根盘占用

以下命令需要 root 执行。`df -hT /` 是 2TB 根盘的权威总量；下面的 `du -x` 统计只在同一文件系统内进行，不会把 `/chencen005` 的 GPFS 共享盘混入 2TB 统计。

### 12.1 快速按用户目录统计（推荐）

服务器用户数据直接放在根目录下，例如 `/shanwei`、`/wanli`、`/duqifei`。执行：

```bash
for d in /*; do
  [ -d "$d" ] || continue
  case "$d" in
    /bin|/boot|/dev|/etc|/home|/lib|/lib32|/lib64|/media|/mnt|/opt|/proc|/root|/run|/sbin|/srv|/sys|/tmp|/usr|/var|/workspace|/datasets|/chencen005)
      continue
      ;;
  esac
  du -sx --bytes "$d" 2>/dev/null
done | sort -nr | numfmt --field=1 --to=iec --suffix=B
```

输出格式为“大小 + 目录”。查看某个用户的内部明细：

```bash
du -xhd1 /duqifei 2>/dev/null | sort -hr | head -n 50
du -xhd1 /shanwei 2>/dev/null | sort -hr | head -n 50
```

### 12.2 按文件实际属主统计

如果需要回答“文件 owner 是谁”，使用下面命令。它会扫描根盘所有文件，速度较慢，但适合做完整审计：

```bash
find / -xdev -type f -printf '%u\t%s\n' 2>/dev/null |
awk -F '\t' '{sum[$1] += $2} END {for (u in sum) print sum[u] "\t" u}' |
sort -nr |
numfmt --field=1 --to=iec --suffix=B
```

该统计按文件属主累加，不按目录累加；硬链接或特殊挂载情况下可能与 `df` 存在差异。建议先执行 12.1 定位大用户，再用 12.2 做归属审计。

### 12.3 用户目录中最大的文件

将 `USER` 替换成用户名：

```bash
USER=duqifei
find "/$USER" -xdev -type f -printf '%s\t%p\n' 2>/dev/null |
sort -nr | head -n 100 |
numfmt --field=1 --to=iec --suffix=B
```

清理其他用户目录前必须先确认任务状态和文件 owner，不要因为目录大就直接删除。
