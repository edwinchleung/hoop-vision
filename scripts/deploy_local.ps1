# Start, stop, or show status of the local GPU Streamlit container.
param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "stop", "status")]
    [string]$Command = "status"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

switch ($Command) {
    "start" {
        docker compose -f compose.app.yml up --build -d
    }
    "stop" {
        docker compose -f compose.app.yml down
    }
    "status" {
        docker compose -f compose.app.yml ps
    }
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
