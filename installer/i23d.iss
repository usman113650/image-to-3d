; Inno Setup script for Image to 3D (https://jrsoftware.org/isinfo.php). Build with installer\build.ps1.
; Installs the app (engine code + built UI + launcher) per user, adds Start menu / desktop icons that open the
; app in its own window, and runs setup.ps1 to check (and, with a yes for each, download) the heavy parts:
; Python env, shape models, AutoRemesher, glTF Validator, all under C:\i23d (no Blender or Node.js since R4;
; Node is needed only to build the UI, by build.ps1).

#define AppName "Image to 3D"
#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif
#define Venv "C:\i23d\venv"

[Setup]
AppId={{6C1C3C1E-5D7A-4E07-9D1B-2B0A8E3D6F10}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=usman113650
DefaultDirName={localappdata}\Programs\Image to 3D
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=ImageTo3D-Setup-{#AppVersion}
SetupIconFile=i23d.ico
UninstallDisplayIcon={app}\i23d.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "stage\engine\*"; DestDir: "{app}\engine"; Flags: recursesubdirs ignoreversion
Source: "stage\ui\*"; DestDir: "{app}\ui"; Flags: recursesubdirs ignoreversion
Source: "launch.pyw"; DestDir: "{app}"; Flags: ignoreversion
Source: "setup.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "download_models.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "requirements.lock.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "i23d.ico"; DestDir: "{app}"; Flags: ignoreversion
; meshoptimizer has no Windows wheel on PyPI: build.ps1 builds one, setup.ps1 installs it (no compiler needed)
Source: "wheels\*.whl"; DestDir: "{app}\wheels"; Flags: ignoreversion
Source: "licenses\*"; DestDir: "{app}\wheels"; Flags: ignoreversion
Source: "..\scripts\doctor.py"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{#Venv}\Scripts\pythonw.exe"; Parameters: """{app}\launch.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\i23d.ico"
Name: "{group}\{#AppName} - check setup"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup.ps1"""; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{#Venv}\Scripts\pythonw.exe"; Parameters: """{app}\launch.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\i23d.ico"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Desktop icon"; GroupDescription: "Icons:"

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup.ps1"""; WorkingDir: "{app}"; Description: "Check this PC and set up the models and tools (asks before every download)"; Flags: postinstall skipifsilent
Filename: "{#Venv}\Scripts\pythonw.exe"; Parameters: """{app}\launch.pyw"""; WorkingDir: "{app}"; Description: "Start {#AppName}"; Flags: postinstall nowait skipifsilent unchecked

[InstallDelete]
; An update replaces the code: files a newer version dropped (e.g. 0.1.0's Blender scripts) must not linger.
Type: filesandordirs; Name: "{app}\engine"
Type: filesandordirs; Name: "{app}\ui"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\engine"
; C:\i23d (env, models, tools) and your projects and exports are kept: they are shared and large.
