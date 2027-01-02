#! /bin/bash
# Fail unless a Windows executable has a valid Authenticode signature from the expected publisher.
# Usage: verify_signature.sh <file> <publisher>
set -eu

if [[ $# -ne 2 || -z $1 || -z $2 ]]; then
    echo "Usage: verify_signature.sh <file> <publisher>" >&2
    exit 2
fi

CT2_FILE="$(cygpath -w "$1")" CT2_PUBLISHER="$2" pwsh -NoProfile -NonInteractive -Command '
    $ErrorActionPreference = "Stop"
    $signature = Get-AuthenticodeSignature -LiteralPath $env:CT2_FILE
    $signer = ""
    if ($signature.SignerCertificate) {
        $signer = $signature.SignerCertificate.GetNameInfo("SimpleName", $false)
    }
    Write-Host "$env:CT2_FILE : status=$($signature.Status) signer=$signer"
    if ($signature.Status -ne "Valid" -or $signer -cne $env:CT2_PUBLISHER) {
        [Console]::Error.WriteLine("Expected a valid signature from $env:CT2_PUBLISHER")
        exit 1
    }
'
