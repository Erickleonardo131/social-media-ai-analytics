"""
analizar_video.py — Agente 1: Analista Multimodal agnóstico al nicho vía OpenRouter.
Descarga temporalmente muestras ligeras (.mp4 <= 480p) con yt-dlp,
las envía en base64 al modelo multimodal de Gemini y guarda caché local por URL.
"""

from __future__ import annotations

import base64
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import pandas as pd

MODELO_MULTIMODAL = "google/gemini-3.8-flash"
CACHE_PATH = Path("datos/video_analysis_cache.json")
MAX_VIDEO_BYTES = 30 * 1024 * 1024  # 30 MB límite de seguridad para base64

CATEGORIAS_CONTENIDO = (
    "producto_fisico",
    "servicio",
    "marca_personal",
    "educativo",
    "entretenimiento",
    "otro",
)

DRIVERS_PERMITIDOS = (
    "atractivo_fisico",
    "educativo_beneficios",
    "demostracion_producto",
    "reto_entretenimiento",
    "historia_testimonio",
    "otro",
)

CAMPOS_JSON_CORE = (
    "hook_visual_3s",
    "hook_verbal_3s",
    "formato",
    "driver_principal",
    "protagonismo_producto",
    "replicable_para_marca",
    "cta",
    "resumen_contenido",
    "razon_rendimiento",
)

CAMPOS_JSON_REQUERIDOS = (
    "categoria_contenido",
    *CAMPOS_JSON_CORE,
)

VIDEO_URL_PATTERN = re.compile(
    r"https?://(?:www\.|m\.|vm\.|vt\.)?"
    r"(?:"
    r"tiktok\.com/[^\s<>\"']+"
    r"|instagram\.com/(?:reel|reels|p|tv)/[^\s<>\"']+"
    r"|youtube\.com/shorts/[^\s<>\"']+"
    r"|youtu\.be/[^\s<>\"']+"
    r")",
    re.IGNORECASE,
)

SYSTEM_PROMPT_MULTIMODAL = """
Eres un analista multimodal senior de marketing de contenido en redes sociales (TikTok, Instagram Reels y YouTube Shorts), 100% agnóstico al nicho (productos físicos, servicios, marca personal, educación, entretenimiento, software, bienestar, etc.).

Analiza el video adjunto junto con sus metadatos con total objetividad. No inventes elementos que no estén presentes en el video o audio.
Si el atractivo físico, cuerpo/bikini/ropa mínima o thirst-trap es el motor principal que explica las vistas, clasifica driver_principal como "atractivo_fisico" y marca replicable_para_marca como false.

Devuelve ÚNICAMENTE un objeto JSON válido con exactamente estas claves:
{
  "categoria_contenido": "UNO DE: producto_fisico | servicio | marca_personal | educativo | entretenimiento | otro",
  "hook_visual_3s": "descripción breve de lo que se ve en los primeros 3 segundos",
  "hook_verbal_3s": "texto en pantalla o frase hablada en los primeros 3 segundos (o 'Sin hook verbal')",
  "formato": "formato del video (ej. UGC testimonial, demo producto, tutorial educativo, reto, humor/skit, talking head, b-roll estético)",
  "driver_principal": "UNO DE: atractivo_fisico | educativo_beneficios | demostracion_producto | reto_entretenimiento | historia_testimonio | otro",
  "protagonismo_producto": 3,
  "replicable_para_marca": true,
  "cta": "llamada a la acción observada en audio, pantalla o caption (o 'Sin CTA')",
  "resumen_contenido": "resumen conciso de 1-2 frases de lo que ocurre en el video",
  "razon_rendimiento": "explicación concreta basada en el video y métricas de por qué funciona o falla"
}

Reglas estrictas:
- categoria_contenido solo puede ser exactamente uno de: "producto_fisico", "servicio", "marca_personal", "educativo", "entretenimiento", "otro".
- driver_principal solo puede ser exactamente uno de: "atractivo_fisico", "educativo_beneficios", "demostracion_producto", "reto_entretenimiento", "historia_testimonio", "otro".
- protagonismo_producto debe ser un entero entre 1 (nulo/apenas visible) y 5 (producto físico como centro total del video) si aplica a un producto físico, o null cuando el contenido NO gire en torno a un producto físico (por ejemplo servicio, marca personal, educativo puro o entretenimiento).
- replicable_para_marca debe ser booleano (true o false): false si depende de atractivo físico, fama personal irreplicable, polémica ajena al mensaje o factores que una marca no debería replicar.
- Responde siempre en español y SOLO con el objeto JSON.
""".strip()


def extraer_url_video(texto: str) -> str | None:
    """Extrae la primera URL de TikTok, Instagram Reels/Posts o YouTube Shorts en el texto."""
    if not texto:
        return None
    match = VIDEO_URL_PATTERN.search(texto)
    if not match:
        return None
    return match.group(0).rstrip(".,);:!?\"'")


def detectar_plataforma_url(url: str) -> str:
    host = (urlparse(url).netloc or "").lower()
    if "tiktok.com" in host:
        return "TikTok"
    if "instagram.com" in host:
        return "Instagram"
    if "youtube.com" in host or "youtu.be" in host:
        return "YouTube Shorts"
    return "Web"


def _es_analisis_valido(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("error_descarga") or entry.get("error_analisis") or entry.get("error_detalle"):
        return False
    if not all(k in entry for k in CAMPOS_JSON_CORE):
        return False
    if not str(entry.get("resumen_contenido") or "").strip():
        return False
    if not str(entry.get("razon_rendimiento") or "").strip():
        return False
    if not str(entry.get("hook_visual_3s") or "").strip():
        return False
    return True


def _cargar_cache(cache_path: Path = CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not cache_path.exists():
        return {}
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
    except Exception:
        return {}

    limpio = {
        url: entry
        for url, entry in data.items()
        if isinstance(url, str) and url.strip() and _es_analisis_valido(entry)
    }
    if len(limpio) != len(data):
        _guardar_cache(limpio, cache_path)
    return limpio


def _guardar_cache(cache: dict[str, dict[str, Any]], cache_path: Path = CACHE_PATH) -> None:
    limpio = {
        url: entry
        for url, entry in cache.items()
        if isinstance(url, str) and url.strip() and _es_analisis_valido(entry)
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(limpio, f, ensure_ascii=False, indent=2)


def _limpiar_json(texto: str) -> dict[str, Any]:
    raw = (texto or "").strip()
    if not raw:
        raise ValueError("Respuesta vacía del modelo multimodal.")
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("La respuesta JSON del modelo no es un objeto.")
    return parsed


def _inferir_categoria_fallback(raw: dict[str, Any], driver: str, protagonismo: int | None) -> str:
    if driver == "demostracion_producto" or (protagonismo is not None and protagonismo >= 3):
        return "producto_fisico"
    if driver == "educativo_beneficios":
        return "educativo"
    if driver == "reto_entretenimiento":
        return "entretenimiento"
    if driver == "historia_testimonio":
        return "marca_personal"
    return "otro"


def _normalizar_analisis(raw: dict[str, Any]) -> dict[str, Any]:
    driver = str(raw.get("driver_principal", "otro")).strip().lower()
    if driver not in DRIVERS_PERMITIDOS:
        driver = "otro"

    raw_prot = raw.get("protagonismo_producto")
    if raw_prot is None or (isinstance(raw_prot, str) and raw_prot.strip().lower() in {"", "null", "none", "n/a", "na"}):
        protagonismo: int | None = None
    else:
        try:
            protagonismo = max(1, min(5, int(round(float(raw_prot)))))
        except Exception:
            protagonismo = None

    raw_cat = str(raw.get("categoria_contenido") or "").strip().lower()
    if raw_cat in CATEGORIAS_CONTENIDO:
        categoria = raw_cat
    else:
        categoria = _inferir_categoria_fallback(raw, driver, protagonismo)

    rep_val = raw.get("replicable_para_marca", False)
    if isinstance(rep_val, bool):
        replicable = rep_val
    elif isinstance(rep_val, str):
        replicable = rep_val.strip().lower() in {"true", "1", "si", "sí", "yes"}
    else:
        replicable = bool(rep_val)

    return {
        "categoria_contenido": categoria,
        "hook_visual_3s": str(raw.get("hook_visual_3s") or "").strip(),
        "hook_verbal_3s": str(raw.get("hook_verbal_3s") or "Sin hook verbal").strip(),
        "formato": str(raw.get("formato") or "otro").strip(),
        "driver_principal": driver,
        "protagonismo_producto": protagonismo,
        "replicable_para_marca": replicable,
        "cta": str(raw.get("cta") or "Sin CTA").strip(),
        "resumen_contenido": str(raw.get("resumen_contenido") or "").strip(),
        "razon_rendimiento": str(raw.get("razon_rendimiento") or "").strip(),
    }


def _descargar_video_con_metadatos(url: str) -> tuple[str, dict[str, Any]]:
    import yt_dlp

    with tempfile.TemporaryDirectory(prefix="analytics_video_") as tmpdir:
        tmp_path = Path(tmpdir)
        outtmpl = str(tmp_path / "video.%(ext)s")
        ydl_opts = {
            "format": (
                "best[height<=480][ext=mp4]/"
                "worst[ext=mp4]/"
                "best[ext=mp4]/"
                "best[height<=480]/"
                "best"
            ),
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "max_filesize": MAX_VIDEO_BYTES,
            "socket_timeout": 30,
            "retries": 2,
        }

        info: dict[str, Any] = {}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            extracted = ydl.extract_info(url, download=True)
            if isinstance(extracted, dict):
                info = extracted

        archivos = [
            p for p in tmp_path.iterdir()
            if p.is_file() and not p.name.endswith(".part") and not p.name.endswith(".ytdl")
        ]
        if not archivos:
            raise RuntimeError("yt-dlp no generó ningún archivo descargado.")

        video_file = max(archivos, key=lambda p: p.stat().st_size)
        size = video_file.stat().st_size
        if size == 0:
            raise RuntimeError("El archivo descargado está vacío.")
        if size > MAX_VIDEO_BYTES:
            raise RuntimeError(f"El video excede el límite de tamaño ({size} bytes).")

        raw_bytes = video_file.read_bytes()
        video_b64 = base64.b64encode(raw_bytes).decode("ascii")
        return video_b64, info


def _descargar_video_mp4_base64(url: str) -> str:
    video_b64, _ = _descargar_video_con_metadatos(url)
    return video_b64


def _seleccionar_bottom_diversificado(rest: pd.DataFrame, bottom_n: int) -> list[pd.Series]:
    """
    Selecciona hasta bottom_n contraejemplos de menor viral_score evitando
    repetir cuenta (máximo 1 por cuenta) y mezclando plataformas cuando hay más de una.
    """
    target = max(int(bottom_n), 0)
    if target == 0 or rest.empty:
        return []

    sort_cols = ["viral_score", "views"] if "views" in rest.columns else ["viral_score"]
    ordenado = rest.sort_values(sort_cols, ascending=[True] * len(sort_cols))

    colas_por_plataforma: list[list[pd.Series]] = []
    if "platform" in ordenado.columns:
        plataformas = []
        for val in ordenado["platform"].fillna("Desconocida").astype(str).str.strip():
            if val not in plataformas:
                plataformas.append(val)
        for plat in plataformas:
            subset = ordenado[ordenado["platform"].fillna("Desconocida").astype(str).str.strip() == plat]
            colas_por_plataforma.append([row for _, row in subset.iterrows()])
    else:
        colas_por_plataforma.append([row for _, row in ordenado.iterrows()])

    seleccionados: list[pd.Series] = []
    cuentas_usadas: set[str] = set()
    indices = [0] * len(colas_por_plataforma)

    while len(seleccionados) < target:
        progreso = False
        for i, cola in enumerate(colas_por_plataforma):
            if len(seleccionados) >= target:
                break
            while indices[i] < len(cola):
                candidato = cola[indices[i]]
                indices[i] += 1
                cuenta_key = str(candidato.get("account") or "").strip().lower()
                if cuenta_key and cuenta_key in cuentas_usadas:
                    continue
                if cuenta_key:
                    cuentas_usadas.add(cuenta_key)
                seleccionados.append(candidato)
                progreso = True
                break
        if not progreso:
            break

    return seleccionados


def _seleccionar_muestra(df: pd.DataFrame, top_n: int, bottom_n: int) -> list[tuple[str, pd.Series]]:
    if df is None or df.empty:
        return []

    work = df.copy()
    if "url" not in work.columns or "viral_score" not in work.columns:
        return []

    work["url"] = work["url"].fillna("").astype(str).str.strip()
    work = work[work["url"] != ""].copy()
    work["viral_score"] = pd.to_numeric(work["viral_score"], errors="coerce")
    work = work.dropna(subset=["viral_score"]).copy()

    if "views" in work.columns:
        work["views"] = pd.to_numeric(work["views"], errors="coerce").fillna(0)
        work = work.sort_values(["viral_score", "views"], ascending=[False, False])
    else:
        work = work.sort_values("viral_score", ascending=False)

    work = work.drop_duplicates(subset=["url"], keep="first")

    top_df = work.head(max(int(top_n), 0))
    top_urls = set(top_df["url"].tolist())

    rest = work[~work["url"].isin(top_urls)]
    bottom_rows = _seleccionar_bottom_diversificado(rest, bottom_n=bottom_n)

    seleccion: list[tuple[str, pd.Series]] = []
    for _, row in top_df.iterrows():
        seleccion.append(("top", row))
    for row in bottom_rows:
        seleccion.append(("bottom", row))
    return seleccion


def _row_metadata(row: pd.Series, grupo: str) -> dict[str, Any]:
    def _safe_int(val: Any) -> int:
        try:
            return int(float(val))
        except Exception:
            return 0

    def _safe_float(val: Any) -> float:
        try:
            return round(float(val), 2)
        except Exception:
            return 0.0

    return {
        "grupo": grupo,
        "url": str(row.get("url") or "").strip(),
        "platform": str(row.get("platform") or "").strip(),
        "account": str(row.get("account") or "unknown").strip(),
        "views": _safe_int(row.get("views", 0)),
        "likes": _safe_int(row.get("likes", 0)),
        "comments": _safe_int(row.get("comments", 0)),
        "shares": _safe_int(row.get("shares", 0)),
        "engagement_rate": _safe_float(row.get("engagement_rate", 0.0)),
        "viral_score": _safe_float(row.get("viral_score", 0.0)),
        "duration_secs": _safe_int(row.get("duration_secs", 0)),
        "description": str(row.get("description") or "").strip(),
        "hashtags": str(row.get("hashtags") or "").strip(),
    }


def _analizar_video_con_llm(
    client: Any,
    meta: dict[str, Any],
    video_b64: str,
    contexto_usuario: str = "",
) -> dict[str, Any]:
    lineas = [
        f"Plataforma: {meta.get('platform') or detectar_plataforma_url(meta.get('url', ''))}",
        f"Cuenta / Creador: @{meta.get('account') or 'desconocido'}",
    ]
    if meta.get("grupo") in {"top", "bottom"}:
        lineas.append(
            f"Grupo de muestra: {'Top viral' if meta['grupo'] == 'top' else 'Contraejemplo bajo rendimiento'}"
        )
    if meta.get("views") is not None:
        lineas.append(
            f"Views: {int(meta.get('views') or 0):,} | Likes: {int(meta.get('likes') or 0):,} | "
            f"Comentarios: {int(meta.get('comments') or 0):,} | Shares: {int(meta.get('shares') or 0):,}"
        )
    if meta.get("engagement_rate") is not None:
        lineas.append(f"Engagement rate: {meta['engagement_rate']}%")
    if meta.get("viral_score") is not None:
        lineas.append(f"Viral score: {meta['viral_score']}")
    if meta.get("duration_secs"):
        lineas.append(f"Duración (segundos): {meta['duration_secs']}")
    if meta.get("description"):
        lineas.append(f"Descripción / Caption: {str(meta['description'])[:400]}")
    if meta.get("hashtags") and str(meta.get("hashtags")).lower() != "nan":
        lineas.append(f"Hashtags: {meta['hashtags']}")
    if contexto_usuario.strip():
        lineas.append(f"Contexto / pregunta del usuario: {contexto_usuario.strip()[:400]}")

    user_text = "\n".join(lineas) + "\n\nAnaliza el video adjunto y responde estrictamente con el JSON solicitado."

    resp = client.chat.completions.create(
        model=MODELO_MULTIMODAL,
        response_format={"type": "json_object"},
        max_tokens=2500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_MULTIMODAL},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": f"data:video/mp4;base64,{video_b64}",
                        },
                    },
                ],
            },
        ],
    )
    content = (resp.choices[0].message.content or "").strip()
    parsed = _limpiar_json(content)
    normalizado = _normalizar_analisis(parsed)
    if not _es_analisis_valido(normalizado):
        raise ValueError("El modelo devolvió un análisis incompleto o vacío.")
    return normalizado


def analizar_video_individual(url: str, contexto_usuario: str = "") -> dict[str, Any]:
    """
    Analiza cualquier URL individual de TikTok, Instagram Reels o YouTube Shorts
    (aunque no esté en videos_latest.csv), reutilizando yt-dlp (<=480p),
    google/gemini-3.8-flash y el caché local en datos/video_analysis_cache.json.
    """
    from agent import get_client

    clean_url = (url or "").strip()
    plataforma = detectar_plataforma_url(clean_url)
    if not clean_url:
        return {
            "url": "",
            "platform": plataforma,
            "from_cache": False,
            "error_descarga": True,
            "error_detalle": "URL vacía.",
        }

    cache = _cargar_cache()
    cached = cache.get(clean_url)
    if _es_analisis_valido(cached):
        return {
            "url": clean_url,
            "platform": plataforma,
            **_normalizar_analisis(cached),
            "from_cache": True,
            "error_descarga": False,
        }

    try:
        video_b64, info = _descargar_video_con_metadatos(clean_url)
    except Exception as exc:
        print(f"[AnalistaMultimodal][IndividualDescargaError] {clean_url}: {type(exc).__name__}: {exc}")
        return {
            "url": clean_url,
            "platform": plataforma,
            "from_cache": False,
            "error_descarga": True,
            "error_detalle": str(exc),
        }

    caption = str(info.get("description") or info.get("title") or "").strip()
    hashtags = " ".join(re.findall(r"#\w+", caption))
    meta: dict[str, Any] = {
        "url": clean_url,
        "platform": plataforma,
        "account": str(info.get("uploader_id") or info.get("uploader") or info.get("channel") or "desconocido").strip(),
        "views": int(info.get("view_count") or 0) if info.get("view_count") is not None else None,
        "likes": int(info.get("like_count") or 0) if info.get("like_count") is not None else None,
        "comments": int(info.get("comment_count") or 0) if info.get("comment_count") is not None else None,
        "shares": int(info.get("repost_count") or 0) if info.get("repost_count") is not None else None,
        "duration_secs": int(round(float(info.get("duration") or 0))) if info.get("duration") else 0,
        "description": caption[:400],
        "hashtags": hashtags,
    }

    try:
        client = get_client()
        analisis = _analizar_video_con_llm(client, meta, video_b64, contexto_usuario=contexto_usuario)
        cache[clean_url] = {
            **analisis,
            "platform": plataforma,
            "account": meta["account"],
            "modelo": MODELO_MULTIMODAL,
            "analizado_en": datetime.now(timezone.utc).isoformat(),
        }
        _guardar_cache(cache)
        return {
            **meta,
            **analisis,
            "from_cache": False,
            "error_descarga": False,
        }
    except Exception as exc:
        print(f"[AnalistaMultimodal][IndividualLLMError] {clean_url}: {type(exc).__name__}: {exc}")
        return {
            **meta,
            "from_cache": False,
            "error_descarga": False,
            "error_analisis": True,
            "error_detalle": str(exc),
        }


def analizar_muestra_videos(
    df: pd.DataFrame,
    top_n: int = 8,
    bottom_n: int = 3,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """
    Agente 1 — Analista Multimodal.
    Selecciona top_n videos con mayor viral_score y bottom_n contraejemplos diversificados
    con menor viral_score, usa caché local en datos/video_analysis_cache.json indexado por url,
    y analiza con MODELO_MULTIMODAL los videos no cacheados.
    """
    from agent import get_client

    seleccion = _seleccionar_muestra(df, top_n=top_n, bottom_n=bottom_n)
    total = len(seleccion)
    if total == 0:
        return []

    cache = _cargar_cache()
    resultados: list[dict[str, Any]] = []
    client = None

    for idx, (grupo, row) in enumerate(seleccion, start=1):
        meta = _row_metadata(row, grupo)
        url = meta["url"]
        etiqueta = f"@{meta['account']} ({meta['platform']})"

        cached = cache.get(url)
        if _es_analisis_valido(cached):
            if progress_callback:
                progress_callback(idx, total, f"Usando caché ({idx}/{total}): {etiqueta}")
            entry = {**meta, **_normalizar_analisis(cached), "from_cache": True, "error_descarga": False}
            resultados.append(entry)
            continue

        if progress_callback:
            progress_callback(idx, total, f"Descargando y analizando ({idx}/{total}): {etiqueta}")

        try:
            video_b64 = _descargar_video_mp4_base64(url)
        except Exception as exc:
            print(f"[AnalistaMultimodal][DescargaError] {url}: {type(exc).__name__}: {exc}")
            resultados.append(
                {
                    **meta,
                    "from_cache": False,
                    "error_descarga": True,
                    "error_detalle": str(exc),
                }
            )
            continue

        if client is None:
            client = get_client()

        try:
            analisis = _analizar_video_con_llm(client, meta, video_b64)
            cache[url] = {
                **analisis,
                "modelo": MODELO_MULTIMODAL,
                "analizado_en": datetime.now(timezone.utc).isoformat(),
            }
            _guardar_cache(cache)
            resultados.append(
                {
                    **meta,
                    **analisis,
                    "from_cache": False,
                    "error_descarga": False,
                }
            )
        except Exception as exc:
            print(f"[AnalistaMultimodal][LLMError] {url}: {type(exc).__name__}: {exc}")
            resultados.append(
                {
                    **meta,
                    "from_cache": False,
                    "error_descarga": False,
                    "error_analisis": True,
                    "error_detalle": str(exc),
                }
            )

    return resultados


if __name__ == "__main__":
    from agent import cargar_datos

    df_datos, _ = cargar_datos()
    muestra = analizar_muestra_videos(df_datos)
    print(json.dumps(muestra, ensure_ascii=False, indent=2))
