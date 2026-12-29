import numpy as np


def confusion(y, pred, peso, n):
    m = y >= 0
    return np.bincount(y[m] * n + pred[m], weights=peso[m], minlength=n * n).reshape(n, n)


def por_clase(c):
    """Precision, exhaustividad, F1 y soporte de cada clase (renglon = clase real)."""
    acierto, soporte, predicho = np.diag(c), c.sum(1), c.sum(0)
    precision = np.divide(acierto, predicho, out=np.zeros_like(acierto), where=predicho > 0)
    exhaustividad = np.divide(acierto, soporte, out=np.zeros_like(acierto), where=soporte > 0)
    suma = precision + exhaustividad
    f1 = np.divide(2 * precision * exhaustividad, suma, out=np.zeros_like(acierto), where=suma > 0)
    return precision, exhaustividad, f1, soporte


def resumen(y, logits, peso):
    """Metricas de un nivel; cada nombre distinto pesa 1, repartido entre sus codigos."""
    n = logits.shape[1]
    top3 = np.argpartition(-logits, min(3, n - 1), axis=1)[:, :3]
    c = confusion(y, logits.argmax(1), peso, n)
    _, exh, f1, soporte = por_clase(c)
    m = y >= 0
    hay = soporte > 0
    return {
        "macro_f1": float(f1[hay].mean()),
        "exactitud_balanceada": float(exh[hay].mean()),
        "exactitud": float(np.diag(c).sum() / c.sum()),
        "f1_ponderado": float((f1 * soporte).sum() / soporte.sum()),
        "top3": float((peso[m] * (top3[m] == y[m, None]).any(1)).sum() / peso[m].sum()),
    }
