# Windows Code Signing and SmartScreen

The Windows installer is a ~140 MB PyInstaller executable. Two properties of that
binary decide whether a tester can actually launch it, and they are independent:

1. **The version resource** — what Explorer's *Details* tab and the SmartScreen
   prompt read back. Generated automatically (section 1).
2. **The Authenticode signature** — the only durable fix for SmartScreen. Needs a
   certificate someone has to obtain (section 2), and is *optional* in CI so builds
   keep working without one (section 3).

---

## The failure this exists to fix

A downloaded installer carries **mark-of-the-web** (MOTW): an alternate NTFS data
stream named `Zone.Identifier` recording that the file came from the Internet zone.
For an unsigned binary with no reputation, SmartScreen refuses the launch and
returns **Win32 error 1223** (`ERROR_CANCELLED`, "The operation was canceled by the
user").

Explorer's double-click path **swallows that error code**. The result is that
double-clicking the installer does nothing at all — no window, no dialog, no error.
Running the same file from PowerShell surfaces the failure; the shell does not.
That is why this reads as a broken build rather than a security block.

Confirm it on an affected machine:

```powershell
$exe = "C:\path\to\BFS2-Installer.exe"

# Is mark-of-the-web present?
Get-Item $exe -Stream * | Select-Object Stream, Length
# A "Zone.Identifier" row means MOTW is set.

Get-Content $exe -Stream Zone.Identifier -ErrorAction SilentlyContinue
# ZoneId=3 is the Internet zone.

# Is it signed?
Get-AuthenticodeSignature $exe | Format-List Status, StatusMessage, SignerCertificate
```

`NotSigned` on its own blocks nothing. It is **unsigned *plus* Internet-zone MOTW**
together that trips SmartScreen.

### Immediate workaround for testers

```powershell
Unblock-File "C:\path\to\BFS2-Installer.exe"
```

or right-click the file → **Properties** → check **Unblock** → OK. Either strips the
`Zone.Identifier` stream, after which the installer launches normally.

MOTW rides along with the file, so this **recurs for every new build** pulled through
a browser, a share, or a chat client. It is a per-download workaround, not a fix.

### If unblocking does not help

Then the block is not SmartScreen but an **enterprise app-control policy** — WDAC
(Windows Defender Application Control) or AppLocker, enforced by a domain admin.
Those evaluate the code-integrity policy regardless of zone, so `Unblock-File` has no
effect. Check for it:

```powershell
Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard |
  Select-Object -ExpandProperty CodeIntegrityPolicyEnforcementStatus
# 0 = off, 1 = audit mode, 2 = enforced

Get-AppLockerPolicy -Effective -Xml   # non-empty means AppLocker rules exist

# Blocked launches land here:
Get-WinEvent -LogName 'Microsoft-Windows-CodeIntegrity/Operational' -MaxEvents 20
Get-WinEvent -LogName 'Microsoft-Windows-AppLocker/EXE and DLL' -MaxEvents 20
```

For that case a **public** CA is irrelevant. What the admin needs is a certificate
their policy will accept — typically one issued by the organization's own internal
CA, whose root is already deployed to domain-joined machines — plus a publisher rule
naming it. The PFX path below is exactly the right shape for that.

---

## 1. Version resource (automatic)

`install/build_installer.py` generates a PyInstaller version file on Windows builds
and passes it to `EXE(version=...)`. Without it, PyInstaller emits an executable with
a **completely empty** version block: no `FileDescription`, no `FileVersion`, no
`ProductName`. A large unsigned binary with a blank version block is close to the
worst possible reputation profile for both SmartScreen and Defender's heuristics.

The strings live in constants at the top of `build_installer.py`
(`COMPANY_NAME`, `PRODUCT_NAME`, `FILE_DESCRIPTION`, `COPYRIGHT_HOLDER`,
`COPYRIGHT_AUTHOR`); the version numbers come from `pyproject.toml`.

`CompanyName` is **cosmetic and independent of the signature** — Windows shows the
*certificate subject* as "Publisher" in the SmartScreen and UAC dialogs. Keep the two
in agreement anyway, so the file properties and the trust prompt do not name different
organizations.

The build also sets `upx=False`. UPX packing is a first-order Defender heuristic (a
packed entry point is what most commodity malware looks like), it saves little on a
binary that is already mostly compressed wheels, and it invalidates the PE checksum
that Authenticode writes.

Verify on any built exe:

```powershell
(Get-Item .\BFS2-Installer.exe).VersionInfo | Format-List *
```

The installer-build workflow asserts these fields are non-empty and fails the build
if the version file did not get applied.

---

## 2. Obtaining a certificate

Everything below this line is blocked on a certificate existing. Getting one is a
procurement conversation, not a code change.

### An organization or an individual developer

A publicly trusted code-signing certificate names a validated identity: either an
organization's legal name or an individual developer's. For an organization the CN
must be the entity's validated legal name (CA/Browser Forum Code Signing Baseline
Requirements), and custom CN/O values are not accepted. Azure Artifact Signing's
prerequisites add a geographic constraint:

- **Public Trust for organizations** is available in the United States, Canada, the
  European Union, the United Kingdom, Australia, New Zealand, Japan, South Korea,
  Singapore, Switzerland, Norway and Israel.
- **Individual developers must be located in the United States or Canada**, and the
  billing account type has to match the validation type — an individual billing account
  cannot validate an organization identity, or vice versa.
- **Private Trust has no geographic restriction** (see Route B).

Check the [current prerequisites](https://learn.microsoft.com/azure/artifact-signing/quickstart)
before applying; this list moves. If the organization falls outside it, Microsoft's own
guidance is to buy an OV certificate from a CA in the Microsoft Root Certificate Program.

The certificate's subject is what Windows shows as "Publisher". BFS2 is signed with
an **individual** identity, so `COMPANY_NAME` in `build_installer.py` is the
maintainer's name, matching that subject. If the signing identity ever moves to an
organization, change `COMPANY_NAME` with it.

### Ask IT two questions first

Either answer can end the process early.

1. **Does the organization already hold a code-signing certificate?** If so, what is
   needed is access to the signing service or HSM, not a purchase.
2. **Is the block SmartScreen or App Control?** Run the diagnostics under "The failure
   this exists to fix" above on an affected machine. A blocked-launch event in the
   CodeIntegrity or AppLocker log means App Control, and a *public* certificate buys
   nothing — see the Private Trust route below.

### Route A — Azure Artifact Signing, Public Trust

For SmartScreen on both managed and unmanaged machines. Renamed from "Trusted Signing"
in early 2026; $9.99/month for 5,000 signatures and one certificate profile, $99.99 for
100,000 signatures and ten.

1. Create an **Artifact Signing account** in an Azure subscription the organization owns.
2. Submit an **organization Identity Validation**. A named representative also completes
   individual ID verification through Microsoft's third-party verifier. A failed
   validation returns no stated reason, so budget days rather than hours.
3. Create a **Public Trust certificate profile**.
4. Create an App Registration and grant it the **Trusted Signing Certificate Profile
   Signer** role on the account.
5. Populate the secrets and variables in Option B below.

> These certificates are renewed daily and are valid for **72 hours**. Signatures
> outlive them only because they are countersigned, so never remove `/tr` or
> `timestamp-rfc3161` from the workflow. For the same reason, never pin trust to an
> end-entity thumbprint or public key — use the durable identity EKU.

### Route B — App Control / WDAC on managed machines

Azure Artifact Signing also offers a **Private Trust** profile whose CA hierarchy is
deliberately absent from every root program: it exists to be pinned in App Control for
Business (formerly WDAC) policies. An admin adds a rule trusting that identity and every
future build passes, with public reputation never entering into it.

An organization that runs its own PKI can do the same thing for free: an internally
issued certificate plus a publisher rule. That one arrives as a `.pfx` and goes straight
into Option A below.

### Route C — EV certificate on a cloud HSM

SSL.com eSigner, DigiCert KeyLocker and similar, roughly $400+/year.

**EV does not buy a SmartScreen shortcut.** It used to: signing with an EV certificate
once conferred positive reputation by default. Microsoft removed that behaviour, and its
current guidance is explicit that users may still see warnings on a validly signed file
until reputation accrues for the file, publisher and certificate. An EV certificate is
worth buying for enterprise procurement requirements, not for SmartScreen — paying the
premium to skip the warm-up buys nothing.

### What not to buy

**An OV certificate on a USB token.** Cheapest sticker price, and it cannot be automated
from a hosted CI runner — the key never leaves the token, so a human plugs it in and
signs by hand for every release. That is the failure mode the secret-gated workflow
exists to avoid.

---

## 3. Authenticode signing (needs a certificate)

`.github/workflows/build-installer.yml` signs the Windows installer if — and only if
— credentials are configured. With none set it emits a warning and ships an unsigned
build, so the release pipeline keeps working before a certificate exists.

The workflow picks a backend by which secrets are present:

| Secrets present | Backend |
|---|---|
| `WINDOWS_SIGNING_PFX_BASE64` | PFX + `signtool` |
| `AZURE_SIGNING_CLIENT_ID` (and no PFX) | Azure Artifact Signing |
| neither | unsigned, with a warning |

Both paths **timestamp** the signature (`/tr`, RFC 3161), so it stays valid after the
certificate expires.

### Option A — PFX certificate

A `.pfx` (PKCS#12) holds the private key plus the certificate chain, password
protected.

> **Caveat.** Since the CA/Browser Forum baseline requirements of June 2023, public
> CAs **no longer issue code-signing certificates as downloadable PFX files** — the
> private key must be generated on FIPS 140-2 Level 2 hardware (a USB token or a
> cloud HSM). So this path applies to an **internal-CA certificate** (the right
> answer for a WDAC/AppLocker block on domain-joined machines) or a pre-2023 OV
> certificate still inside its validity window. It cannot give you public SmartScreen
> trust from a modern public CA.

Set these as **repository secrets** (Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `WINDOWS_SIGNING_PFX_BASE64` | The `.pfx` file, base64-encoded |
| `WINDOWS_SIGNING_PFX_PASSWORD` | Its password |

```powershell
[Convert]::ToBase64String([IO.File]::ReadAllBytes("cert.pfx")) | Set-Clipboard
```

```bash
base64 -w0 cert.pfx      # Linux
base64 -i cert.pfx       # macOS
```

The workflow writes the decoded PFX under `RUNNER_TEMP` — outside the workspace, so it
can never be swept into an artifact upload — and deletes it in a `finally` block even
if signing throws.

### Option B — Azure Artifact Signing

Microsoft's cloud signing service (formerly Trusted Signing), roughly $10/month. No
HSM hardware to manage, and certificates chain to a Microsoft root, so SmartScreen
reputation accrues quickly. This is the practical modern replacement for what an "OV
PFX" used to be.

Setup: create a Code Signing account and a Certificate Profile in the Azure portal,
complete identity validation, then create an App Registration and grant it the
**Trusted Signing Certificate Profile Signer** role on the account.

Repository **secrets**:

| Secret | Value |
|---|---|
| `AZURE_SIGNING_TENANT_ID` | Directory (tenant) ID |
| `AZURE_SIGNING_CLIENT_ID` | App registration client ID |
| `AZURE_SIGNING_CLIENT_SECRET` | App registration client secret |

Repository **variables** (not secret — Settings → Secrets and variables → Actions →
Variables):

| Variable | Example |
|---|---|
| `AZURE_SIGNING_ENDPOINT` | `https://eus.codesigning.azure.net` |
| `AZURE_SIGNING_ACCOUNT` | your Code Signing account name |
| `AZURE_SIGNING_CERT_PROFILE` | your certificate profile name |

The endpoint region must match the region the signing account was created in.

### Verifying a signed build

The workflow already checks this and fails the build if signing was attempted but the
signature is not `Valid`. To check by hand:

```powershell
Get-AuthenticodeSignature .\BFS2-Installer.exe | Format-List *
```

`Status` must be `Valid`, and `SignerCertificate.Subject` should name your
organization.

---

## Reputation, and what signing does not fix

An OV or internal certificate does not grant instant SmartScreen trust. Reputation
accrues per publisher over downloads and time, so early builds signed with a new
certificate may still warn. Two things help:

- **Keep signing every release with the same certificate.** Reputation is tied to the
  publisher identity, and it resets if you switch certificates.
- **Submit false positives to Microsoft** at
  <https://www.microsoft.com/en-us/wdsi/filesubmission> when Defender flags a build.

There is no way to buy past this. EV certificates once conferred reputation by default;
Microsoft removed that, so an EV-signed binary warms up like any other. Renewing or
switching certificates can also affect the accrued reputation — a new thumbprint is a
distinct entity to SmartScreen and does not automatically inherit the old certificate's
standing, though keeping the Subject fields identical helps — which is a further reason
to keep signing with one certificate for as long as possible.

Until signing is provisioned, keep the `Unblock-File` note in the release notes —
otherwise every tester hits the same silent failure with no reason to suspect MOTW.
