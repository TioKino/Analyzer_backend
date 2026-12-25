"""Una CVE ignorada en pip-audit es una excepción con fecha de caducidad.

pip-audit es obligatorio en el CI (CLAUDE.md del backend). Si una CVE se
ignora porque no hay versión que la arregle, tiene que llevar su motivo en
el workflow, y tiene que dejar de ignorarse en cuanto el paquete afectado
pase de la versión vulnerable: si no, el `--ignore-vuln` se queda para
siempre y tapa lo que venga.
"""

import pathlib
import re

RAIZ = pathlib.Path(__file__).parent
WORKFLOW = RAIZ / ".github" / "workflows" / "test.yml"

# CVE ignorada -> (paquete, versión vulnerable). Al subir el paquete en
# requirements.txt, este test pide quitar la CVE del workflow y de aquí.
IGNORADAS = {
    "CVE-2026-137940": ("pillow", "13.0.0"),
}


def _requisitos():
    r = {}
    for linea in (RAIZ / "requirements.txt").read_text().splitlines():
        m = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s;#]+)", linea)
        if m:
            r[m.group(1).lower()] = m.group(2)
    return r


def test_cada_cve_ignorada_esta_explicada_aqui_y_en_el_workflow():
    flujo = WORKFLOW.read_text()
    en_el_flujo = set(re.findall(r"--ignore-vuln\s+(\S+)", flujo))
    assert en_el_flujo == set(IGNORADAS), (
        "las CVE ignoradas del workflow y las de este test no coinciden")
    for cve in IGNORADAS:
        assert flujo.count(cve) >= 2, f"{cve} sin su motivo en el comentario"


def test_una_cve_ignorada_se_quita_al_subir_el_paquete():
    req = _requisitos()
    for cve, (paquete, version) in IGNORADAS.items():
        assert req.get(paquete) == version, (
            f"{paquete} ya no está en {version}: quita --ignore-vuln {cve} "
            "del workflow y de IGNORADAS")
