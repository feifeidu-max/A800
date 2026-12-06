$ErrorActionPreference = 'Stop'
$p = 'C:\Ai\a800\新方法\双教师\工作二_TTA\CSCWD2027投稿\中文版_v1\main_zh.tex'
$t = [IO.File]::ReadAllText($p, [Text.Encoding]::UTF8)
Set-Clipboard -Value $t
$c = Get-Clipboard -Raw
Write-Output ("clipboard_chars=" + $c.Length)
Write-Output ("has_chinese_title=" + $c.Contains('支持引导读出'))
