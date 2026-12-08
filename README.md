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
