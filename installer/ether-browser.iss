; Ether Browser - Windows installer (Inno Setup 6)
; Build after PyInstaller:  iscc installer\ether-browser.iss
; Output: installer\Output\EtherBrowser-Setup-<version>.exe

#define AppName "Ether Browser"
#define AppVersion "3.11.0"
#define AppPublisher "Discussions LLC"
#define AppUrl "https://discussionsnetwork.co/ether-browser.html"
#define SourceUrl "https://github.com/matthew-c-devall/ether-browser-sdr"

[Setup]
AppId={{3B7C1E52-8A4D-4F0E-9C61-2D5E7A9B4E38}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppUrl}
AppSupportURL={#SourceUrl}
AppUpdatesURL={#SourceUrl}/releases
VersionInfoVersion={#AppVersion}.0
VersionInfoDescription={#AppName} setup
VersionInfoProductName={#AppName}
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DisableDirPage=no
; Install for the current user by default (no administrator needed); the dialog lets
; the user choose an all-users install instead.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=Output
OutputBaseFilename=EtherBrowser-Setup-{#AppVersion}
UninstallDisplayName={#AppName}
LicenseFile=..\LICENSE
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ShowLanguageDialog=no
CloseApplications=no
UsedUserAreasWarning=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
; Both are UNCHECKED by default: nothing is added unless you tick it.
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
Name: "startmenu"; Description: "Add to Start menu"; Flags: unchecked

[Files]
; PyInstaller onedir output (dist\EtherBrowser). rtlsdr.dll is not included.
Source: "..\dist\EtherBrowser\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
; FT8 decoder and its MIT license. PyInstaller 6 puts bundled data in _internal, which is
; sys._MEIPASS in the frozen app; modules/ft8_decode.py loads ebft8.dll from
; sys._MEIPASS\modules\ft8. Listed explicitly so the installer always carries them.
Source: "..\modules\ft8\ebft8.dll"; DestDir: "{app}\_internal\modules\ft8"; Flags: ignoreversion
Source: "..\third_party\ft8_lib\LICENSE"; DestDir: "{app}\_internal\third_party\ft8_lib"; Flags: ignoreversion

[Dirs]
; Where the user places the RTL-SDR Blog rtlsdr.dll for live reception.
Name: "{app}\drivers"

[Icons]
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\EtherBrowser.exe"; WorkingDir: "{app}"; Comment: "Ether Browser - RTL-SDR FM/AM radio"; Tasks: desktopicon
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\EtherBrowser.exe"; WorkingDir: "{app}"; Comment: "Ether Browser - RTL-SDR FM/AM radio"; Tasks: startmenu

[Run]
Filename: "{app}\EtherBrowser.exe"; WorkingDir: "{app}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[Messages]
FinishedLabel=Setup has finished installing [name] on your computer.%n%nSimulated RF (Demo) mode works right away, with no hardware. For live FM and AM reception you need an RTL-SDR dongle and the WinUSB driver installed with Zadig. On first start, SDR Setup can download the official RTL-SDR Blog rtlsdr.dll for you (only if you agree), or you can choose a copy you already have. rtlsdr.dll is not included.
