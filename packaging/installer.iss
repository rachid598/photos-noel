; Installateur Windows de PhotoStudio École (Inno Setup 6)
;   iscc /DAppVersion=1.0.0 /DSourceDir=..\dist\PhotoStudioEcole packaging\installer.iss
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\PhotoStudioEcole"
#endif

[Setup]
AppId={{8C7D3B2E-6E1F-4C4B-9E0B-5E3A1F2D7C11}
AppName=PhotoStudio École
AppVersion={#AppVersion}
AppVerName=PhotoStudio École {#AppVersion}
AppPublisher=PhotoStudio École
DefaultDirName={autopf}\PhotoStudio Ecole
DefaultGroupName=PhotoStudio École
DisableProgramGroupPage=yes
; Installation possible sans droits administrateur (poste d'enseignant)
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=PhotoStudioEcole-{#AppVersion}-Windows-x64-Installation
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\PhotoStudioEcole.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\LICENSE

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[Tasks]
Name: "desktopicon"; Description: "Créer un raccourci sur le Bureau"; GroupDescription: "Raccourcis :"
Name: "assoc"; Description: "Ouvrir les projets .psproj avec PhotoStudio École"; GroupDescription: "Associations :"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\PhotoStudio École"; Filename: "{app}\PhotoStudioEcole.exe"
Name: "{autodesktop}\PhotoStudio École"; Filename: "{app}\PhotoStudioEcole.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.psproj"; ValueType: string; ValueName: ""; ValueData: "PhotoStudioEcole.Projet"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\PhotoStudioEcole.Projet"; ValueType: string; ValueName: ""; ValueData: "Projet PhotoStudio École"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\PhotoStudioEcole.Projet\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\PhotoStudioEcole.exe"" ""%1"""; Tasks: assoc

[Run]
Filename: "{app}\PhotoStudioEcole.exe"; Description: "Lancer PhotoStudio École"; Flags: nowait postinstall skipifsilent
