param(
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$BenchmarkResults,
    [int]$MaxSeconds = 1800
)
$ErrorActionPreference = 'Stop'
$resolvedOutput = [IO.Path]::GetFullPath($Output)
$workspaceLogs = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../logs/entropy_lm_research'))
if (-not $resolvedOutput.StartsWith($workspaceLogs + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'GPU telemetry output must stay inside this research workspace'
}
$file = [IO.File]::Open($resolvedOutput, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite)
$writer = [IO.StreamWriter]::new($file)
$deadline = [DateTime]::UtcNow.AddSeconds($MaxSeconds)
try {
    while ([DateTime]::UtcNow -lt $deadline) {
        $case = $null
        $status = $null
        try {
            $benchmark = Get-Content -LiteralPath $BenchmarkResults -Raw | ConvertFrom-Json
            $case = $benchmark.cases[-1].label
            $status = $benchmark.status
        } catch {}
        $sample = @{ utc=[DateTime]::UtcNow.ToString('o'); case=$case; benchmark_status=$status; scope='device-wide Windows WDDM counters; bytes' }
        try {
            $sample.adapters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -OperationTimeoutSec 10 |
                Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted)
        } catch {
            $sample.error = $_.Exception.Message
        }
        $writer.WriteLine(($sample | ConvertTo-Json -Compress -Depth 5))
        $writer.Flush()
        if ($status -in @('completed','incomplete','interrupted','invalidated')) { break }
        Start-Sleep -Seconds 5
    }
} finally {
    $writer.Dispose()
}
