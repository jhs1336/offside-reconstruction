; The desktop app's installer, for Inno Setup. build.py gives it the names and the version, and the folder with everything in it.
;
; It puts the app's own code in a folder of the user's, without asking for an administrator. What is large is downloaded by the
; app at its first start (set_up.py). An update replaces the code and leaves the packages and the models as they are. The user's
; projects are in another folder altogether (backend/api/own_folder.py), which only the question at the end can delete.

[Setup]
AppId={#Id}
AppName={#Name}
AppVersion={#Version}
VersionInfoVersion={#Version}
AppVerName={#Name} {#Version}
; The folder goes by the id, which never changes: a new name does not leave an old copy behind.
DefaultDirName={localappdata}\Programs\{#Id}
DisableProgramGroupPage=yes
; Asked the first time only: in another folder, an update would leave the old copy behind.
DisableDirPage=auto
UsePreviousTasks=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.17763
ExtraDiskSpaceRequired={#Needs}
WizardStyle=modern
SetupIconFile={#Stage}\app.ico
UninstallDisplayIcon={app}\app.ico
UninstallDisplayName={#Name}
OutputDir={#Out}
OutputBaseFilename={#Id}-{#Version}-setup
Compression=lzma2/max
SolidCompression=yes
; The app is asked to end by PrepareToInstall, which waits until it has.
CloseApplications=no
#ifdef Sign
SignTool=sign
SignedUninstaller=yes
#endif

[Tasks]
Name: desktopicon; Description: "Put an icon on the desktop"; Flags: unchecked

[InstallDelete]
; Files that a newer version does not have any more must not stay.
Type: filesandordirs; Name: "{app}\backend"
Type: filesandordirs; Name: "{app}\third_party"
Type: filesandordirs; Name: "{app}\deploy"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#Name}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\deploy\desktop\launch.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app.ico"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\deploy\desktop\launch.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\deploy\desktop\launch.py"""; WorkingDir: "{app}"; Description: "Start {#Name}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Each by its name, and never the whole folder: the user can have chosen one with other things in it.
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\downloads"
Type: filesandordirs; Name: "{app}\backend"
Type: filesandordirs; Name: "{app}\third_party"
Type: filesandordirs; Name: "{app}\deploy"
Type: files; Name: "{app}\installed.json"
Type: files; Name: "{app}\installed.json.part"
Type: dirifempty; Name: "{app}"

[Code]
{ Has the app's own launcher do something, and waits for it. True as well when there is no app yet. }
function Launcher(Args: String): Boolean;
var
  Python, Script: String;
  Code: Integer;
begin
  Python := ExpandConstant('{app}\python\pythonw.exe');
  Script := ExpandConstant('{app}\deploy\desktop\launch.py');
  Result := True;
  if FileExists(Python) and FileExists(Script) then
    Result := Exec(Python, '"' + Script + '" ' + Args, '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not Launcher('--stop') then
    Result := '{#Name} is running and could not be closed. Restart the computer, then start this again.';
end;

{ The Start menu goes by the name, which can change: the entry of the old one goes. }
procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  SetPreviousData(PreviousDataKey, 'Name', '{#Name}');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Before: String;
begin
  if CurStep = ssInstall then
  begin
    Before := GetPreviousData('Name', '');
    if (Before <> '') and (Before <> '{#Name}') then
    begin
      DeleteFile(ExpandConstant('{autoprograms}\') + Before + '.lnk');
      DeleteFile(ExpandConstant('{autodesktop}\') + Before + '.lnk');
    end;
  end;
end;

function InitializeUninstall(): Boolean;
begin
  Result := Launcher('--stop');
  if not Result then
    SuppressibleMsgBox('{#Name} is running and could not be closed. Restart the computer, then remove it.', mbError, MB_OK, IDOK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  { Before the files go: the launcher is one of them. Without an answer (a silent removal) the projects stay. }
  if CurUninstallStep = usUninstall then
    if SuppressibleMsgBox('Delete your projects too?' + #13#10#13#10 +
        'That is every incident you made, with its corrections and answers. It cannot be undone. Your videos stay where they are, but for those that came inside an imported project.' + #13#10#13#10 +
        'If you choose No, they are there again when you install {#Name} the next time.',
        mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      Launcher('--forget everything')
    else
      Launcher('--forget cache');
end;
