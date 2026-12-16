# CPU fallback for Windows machines without the onnxruntime Python package.
# Each batch is a little-endian int32 view count and contiguous float32 NCHW data.
param([Parameter(Mandatory=$true)][string]$ModelPath)
$ErrorActionPreference = "Stop"
$model = [Windows.AI.MachineLearning.LearningModel,Windows.AI.MachineLearning,ContentType=WindowsRuntime]::LoadFromFilePath($ModelPath)
$deviceType = [Windows.AI.MachineLearning.LearningModelDeviceKind,Windows.AI.MachineLearning,ContentType=WindowsRuntime]
$cpu = [Windows.AI.MachineLearning.LearningModelDevice,Windows.AI.MachineLearning,ContentType=WindowsRuntime]::new($deviceType::Cpu)
$session = [Windows.AI.MachineLearning.LearningModelSession,Windows.AI.MachineLearning,ContentType=WindowsRuntime]::new($model, $cpu)
$bindingType = [Windows.AI.MachineLearning.LearningModelBinding,Windows.AI.MachineLearning,ContentType=WindowsRuntime]
$tensorType = [Windows.AI.MachineLearning.TensorFloat,Windows.AI.MachineLearning,ContentType=WindowsRuntime]
$reader = [IO.BinaryReader]::new([Console]::OpenStandardInput())
$writer = [IO.BinaryWriter]::new([Console]::OpenStandardOutput())
try {
    while (($count = $reader.ReadInt32()) -ne 0) {
        if ($count -lt 1 -or $count -gt 10) { throw "Unexpected number of views" }
        $values = [float[]]::new($count * 3 * 224 * 224)
        $bytes = $reader.ReadBytes(4 * $values.Length)
        [Buffer]::BlockCopy($bytes, 0, $values, 0, 4 * $values.Length)
        $binding = $bindingType::new($session)
        $logits = $tensorType::Create([long[]]@($count, 1))
        $binding.Bind("views", $tensorType::CreateFromArray([long[]]@($count, 3, 224, 224), $values))
        $binding.Bind("logits", $logits)
        $null = $session.Evaluate($binding, "member5")
        foreach ($value in $logits.GetAsVectorView()) { $writer.Write([float]$value) }
        $writer.Flush()
    }
} finally {
    $session.Dispose()
    $model.Dispose()
    $reader.Dispose()
    $writer.Dispose()
}
