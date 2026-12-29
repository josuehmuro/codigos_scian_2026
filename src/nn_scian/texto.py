import re
import unicodedata

_NO_ALFANUM = re.compile(r"[^0-9A-ZÑ&]+")
_SIN_NOMBRE = re.compile(r"\bSIN NOMBRE\b")


def reparar(s):
    """Corrige texto UTF-8 leido como latin-1 (hay casos sueltos en el DENUE)."""
    if "Ã" in s or "Â" in s:
        try:
            return s.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
    return s


def limpiar(nombre):
    """Mayusculas, sin acentos (conserva la enie), sin puntuacion y con espacios simples."""
    s = reparar(nombre).upper().replace("Ñ", "\0")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
    return _NO_ALFANUM.sub(" ", s.replace("\0", "Ñ")).strip()


def quitar_leyenda(limpio):
    """Quita "SIN NOMBRE", que el INEGI agrega a los negocios sin rotulo."""
    return " ".join(_SIN_NOMBRE.sub(" ", limpio).split())


def normalizar(nombre):
    return quitar_leyenda(limpiar(nombre))
