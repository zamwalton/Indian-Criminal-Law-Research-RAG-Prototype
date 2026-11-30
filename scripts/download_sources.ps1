param(
    [string]$Destination = (Join-Path (Split-Path -Parent $PSScriptRoot) 'data\raw')
)

$ErrorActionPreference = 'Stop'
$sources = @(
    @{ Name = 'bns_2023.pdf'; Url = 'https://www.mha.gov.in/files/documents/250883_english01042024.pdf' },
    @{ Name = 'bnss_2023.pdf'; Url = 'https://www.mha.gov.in/files/documents/250884_2english_01042024.pdf' },
    @{ Name = 'bsa_2023.pdf'; Url = 'https://www.mha.gov.in/files/documents/250882_english_01042024_0.pdf' }
)

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
foreach ($source in $sources) {
    $target = Join-Path $Destination $source.Name
    if (Test-Path -LiteralPath $target) {
        throw "Refusing to overwrite existing file: $target. Move it aside after reviewing it, then rerun."
    }
    Invoke-WebRequest -Uri $source.Url -OutFile $target
    $bytes = [System.IO.File]::ReadAllBytes($target)
    if ($bytes.Length -lt 4 -or [System.Text.Encoding]::ASCII.GetString($bytes[0..3]) -ne '%PDF') {
        Remove-Item -LiteralPath $target
        throw "Downloaded content was not a PDF: $($source.Name)"
    }
    $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
    [PSCustomObject]@{ File = $target; SHA256 = $hash; Bytes = $bytes.Length; Source = $source.Url }
}
