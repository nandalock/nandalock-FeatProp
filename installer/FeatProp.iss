; FeatProp 安装程序脚本（Inno Setup 6）
; 用法：把本文件放在解压后的 FeatProp\installer 目录下，用 Inno Setup 6 打开并编译。
#define AppVer "0.1.1"

[Setup]
AppId={{6B1E6F1A-4C3D-4B8E-9A55-0F3A7B2C0001}}
AppName=FeatProp 特征传播服务
AppVersion={#AppVer}
AppPublisher=FeatProp
DefaultDirName={localappdata}\FeatProp
DefaultGroupName=FeatProp
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=Output
OutputBaseFilename=FeatProp-Setup-{#AppVer}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Files]
Source: "..\*"; DestDir: "{app}"; Excludes: "installer\*,install.bat,uninstall.bat,selftest_report.txt"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autodesktop}\FeatProp 特征传播服务"; Filename: "{app}\start_service.bat"; WorkingDir: "{app}"
Name: "{group}\FeatProp 特征传播服务"; Filename: "{app}\start_service.bat"; WorkingDir: "{app}"
Name: "{group}\FeatProp 自检"; Filename: "{app}\selftest.bat"; WorkingDir: "{app}"
Name: "{group}\卸载 FeatProp"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\selftest.bat"; Description: "安装完成后运行自检"; Flags: postinstall shellexec skipifsilent unchecked

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
