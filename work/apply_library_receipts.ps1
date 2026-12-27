param([Parameter(Mandatory=$true)][string]$ReceiptPath)
$receipts = Get-Content -LiteralPath $ReceiptPath -Raw | ConvertFrom-Json
foreach ($receipt in $receipts) {
    $target = $receipt.local_path
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { throw "Missing receipt target" }
    $current = Get-Content -LiteralPath $target -Stream 'user.library-file-id' -Raw -ErrorAction SilentlyContinue
    if ($current -and $current.Trim() -ne $receipt.library_file_id) { throw "Library identity conflict" }
    Set-Content -LiteralPath $target -Stream 'user.library-file-id' -Value $receipt.library_file_id -NoNewline
    foreach ($attr in $receipt.xattrs) {
        Set-Content -LiteralPath $target -Stream $attr.name -Value $attr.value -NoNewline
        $actual = Get-Content -LiteralPath $target -Stream $attr.name -Raw
        if ($actual -cne $attr.value) { throw "Metadata verification failed" }
    }
    $actual = Get-Content -LiteralPath $target -Stream 'user.library-file-id' -Raw
    if ($actual -cne $receipt.library_file_id) { throw "Identity verification failed" }
    Write-Output ('Verified metadata: ' + (Split-Path $target -Leaf))
}
