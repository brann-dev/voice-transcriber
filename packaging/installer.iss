; Inno Setup script for Voice Transcriber (per-user install, no admin/UAC prompt required)
; The version comes from packaging\build-windows.ps1 (/DMyAppVersion=...), which reads transcriber\__init__.py.
#define MyAppName "Voice Transcriber"
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#define MyAppExeName "VoiceTranscriber.exe"

[Setup]
AppId={{7B6F5C4E-8F72-4E81-A82C-189D1F21C09E}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
VersionInfoVersion={#MyAppVersion}
DefaultDirName={localappdata}\Programs\VoiceTranscriber
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist\installer
OutputBaseFilename=VoiceTranscriber-Setup
SetupIconFile=..\.build-assets\icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
; The app keeps running in the tray. An update over a running copy would fail on files in use:
; the app holds this mark while it runs (launcher.py), and Setup asks to close it first.
AppMutex=VoiceTranscriberIsRunning
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "..\dist\VoiceTranscriber\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; What an older version installed and this one no longer has must not linger beside it.
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
