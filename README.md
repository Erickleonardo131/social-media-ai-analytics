# Social Media AI Analytics & Automated Reporting

> Pipeline automatizado de extracción de métricas en **TikTok e Instagram**, análisis multimodal/contextual de contenido mediante **modelos de IA (LLMs)** y generación de reportes ejecutivos interactivos en **Streamlit**.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![AI Reporting](https://img.shields.io/badge/IA-Automated%20Reporting-111827)](#arquitectura-y-flujo-de-datos)

---

## Resumen del Proyecto

Este sistema automatiza el monitoreo y diagnóstico de rendimiento de contenido en redes sociales (TikTok e Instagram). En lugar de revisar métricas de forma manual en hojas de cálculo, la herramienta extrae los indicadores clave de cada publicación, los procesa mediante un **agente de Inteligencia Artificial** y entrega reportes estadísticos accionables dentro de un **dashboard web interactivo**.

---

## Arquitectura y Flujo de Datos

```mermaid
flowchart LR
    Sources[TikTok / Instagram] --> Scraper[scraper.py]
    Scraper --> Dataset[(datos/videos_latest.csv)]
    Dataset --> VideoAI[analizar_video.py]
    Dataset --> Agent[agent.py — Agente de Análisis IA]
    VideoAI --> Agent
    Agent --> Dashboard[dashboard.py — Streamlit UI]
```







### Componentes Principales
* **`scraper.py`:** Módulo encargado de la recolección automatizada de métricas de rendimiento (vistas, interacciones, engagement y metadatos) desde TikTok e Instagram, consolidando los resultados en `datos/videos_latest.csv`.
* **`analizar_video.py`:** Procesamiento individual de publicaciones para extraer señales de contenido, patrones de formato y factores asociados al alcance.
* **`agent.py`:** Núcleo de análisis impulsado por Modelos de Lenguaje (LLMs) que interpreta el dataset consolidado, detecta tendencias estadísticas y redacta reportes ejecutivos con recomendaciones accionables.
* **`dashboard.py`:** Interfaz visual construida en **Streamlit** con diseño responsivo (`.streamlit/config.toml`) para explorar métricas, visualizar gráficas comparativas y generar o limpiar reportes de IA bajo demanda.

---

## Estructura del Repositorio

```text
├── .streamlit/
│   └── config.toml           # Configuración visual y responsiva de Streamlit
├── datos/
│   └── videos_latest.csv     # Dataset estructurado con métricas extraídas
├── scraper.py                # Extracción de datos de TikTok e Instagram
├── analizar_video.py         # Análisis individual de métricas y contenido
├── agent.py                  # Agente de IA para generación de reportes estadísticos
├── dashboard.py              # Aplicación web interactiva en Streamlit
└── requirements.txt          # Dependencias del proyecto
```

---

## Instalación y Ejecución Local

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/Erickleonardo131/social-media-ai-analytics.git](https://github.com/Erickleonardo131/social-media-ai-analytics.git)
   cd social-media-ai-analytics
   ```

2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurar variables de entorno:**
   Crea un archivo `.env` en la raíz con tu clave del proveedor de LLM correspondiente (el repositorio incluye `datos/videos_latest.csv` para probar el dashboard de inmediato).

4. **Ejecutar el dashboard:**
   ```bash
   streamlit run dashboard.py
   ```
