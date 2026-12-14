param(
    [Parameter(Mandatory = $true)]
    [int] $FirstWorkerProcessId,
    [Parameter(Mandatory = $true)]
    [int] $SecondWorkerProcessId
)

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class EmbeddingSleepControl
{
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@

$continuous = [uint32] 2147483648
$systemRequired = [uint32] 0x00000001

try {
    $previousState = [EmbeddingSleepControl]::SetThreadExecutionState($continuous -bor $systemRequired)
    if ($previousState -eq 0) {
        throw "Windows rejected the system sleep-prevention request"
    }
    $workerIds = @($FirstWorkerProcessId, $SecondWorkerProcessId)
    while (Get-Process -Id $workerIds -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 30
    }
}
finally {
    [void] [EmbeddingSleepControl]::SetThreadExecutionState($continuous)
}
