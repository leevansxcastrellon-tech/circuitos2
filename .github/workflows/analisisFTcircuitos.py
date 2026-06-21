"""
==============================================================================
 ANÁLISIS AUTOMATIZADO DE FUNCIONES DE TRANSFERENCIA
 Investigación - Circuitos II
 Herramienta reutilizable: solo cambia num/den para cualquier sistema
==============================================================================
Bibliotecas utilizadas:
  - numpy    : álgebra numérica (raíces de polinomios, frecuencias)
  - scipy    : señal procesada (bode, sistema LTI)
  - matplotlib: graficación de diagramas de Bode
  - pandas   : tabla comparativa de resultados
"""

import numpy as np
import scipy.signal as sig
import matplotlib
matplotlib.use('Agg')           # Backend sin display (para guardar PNG)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import importlib.util
if importlib.util.find_spec('pandas') is not None:
    import pandas as pd
else:
    pd = None
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────────────
# CLASE PRINCIPAL: encapsula todo el análisis de una función de transferencia
# ──────────────────────────────────────────────────────────────────────────────

class TransferFunctionAnalyzer:
    """
    Analiza automáticamente una función de transferencia H(s) = N(s)/D(s).

    Parámetros
    ----------
    num  : list  – coeficientes del numerador  (potencias decrecientes de s)
    den  : list  – coeficientes del denominador (potencias decrecientes de s)
    name : str   – nombre descriptivo del sistema
    """

    def __init__(self, num, den, name="Sistema"):
        self.num  = np.array(num,  dtype=float)
        self.den  = np.array(den,  dtype=float)
        self.name = name
        self.system = sig.TransferFunction(self.num, self.den)
        self._compute_all()

    # ──────────────────────────────────────────────────────────────────────
    # CÁLCULO DE PARÁMETROS
    # ──────────────────────────────────────────────────────────────────────

    def _compute_all(self):
        """Orquesta todos los cálculos del sistema."""
        self.zeros  = np.roots(self.num)
        self.poles  = np.roots(self.den)
        self.H_dc   = self._dc_gain()
        w, mag_lin, phase = sig.bode(self.system, n=2000)
        self.w      = w                          # rad/s
        self.mag_dB = mag_lin                    # dB  (scipy ya los da en dB)
        self.phase  = phase                      # grados
        self.cutoff_freqs = self._find_cutoff(w, mag_lin)
        self.bandwidth    = self._find_bandwidth(w, mag_lin)
        self.Q            = self._quality_factor()

    def _dc_gain(self):
        """H(0): ganancia DC evaluando s=0 → razón entre términos independientes."""
        if self.den[-1] == 0:
            return np.inf
        return self.num[-1] / self.den[-1] if len(self.num) == len(self.den) else \
               (self.num[-1] / self.den[-1] if self.num[-1] != 0 else 0)

    def _find_cutoff(self, w, mag_dB):
        """
        Frecuencias de corte: |H(jω)| = |H_max| - 3 dB.
        Matemáticamente: en la fc la potencia cae a la mitad → -3 dB.
        """
        max_dB   = np.max(mag_dB)
        thresh   = max_dB - 3.0
        # Detección de cruces por umbral
        above    = mag_dB >= thresh
        crossings = np.where(np.diff(above.astype(int)))[0]
        fc_list  = []
        for idx in crossings:
            # Interpolación lineal para mayor precisión
            w0, w1   = w[idx], w[idx+1]
            m0, m1   = mag_dB[idx], mag_dB[idx+1]
            if m1 != m0:
                w_cross = w0 + (thresh - m0) * (w1 - w0) / (m1 - m0)
            else:
                w_cross = (w0 + w1) / 2
            fc_list.append(w_cross / (2 * np.pi))   # convertir a Hz
        return sorted(fc_list) if fc_list else [None]

    def _find_bandwidth(self, w, mag_dB):
        """
        BW = f_c2 - f_c1  para sistemas pasa-banda.
        Para LP/HP: BW = f_c (convención: solo una frecuencia de corte).
        """
        fc = [f for f in self.cutoff_freqs if f is not None]
        if len(fc) >= 2:
            return fc[-1] - fc[0]
        elif len(fc) == 1:
            return fc[0]
        return None

    def _quality_factor(self):
        """
        Factor de calidad Q = f0 / BW  (sistemas de 2° orden resonantes/pasa-banda).
        Para filtros con polos complejos conjugados: Q = |polo| / (2·Re(polo negativo)).
        """
        complex_poles = [p for p in self.poles if np.iscomplex(p) and abs(p.imag) > 1e-6]
        if complex_poles:
            p = complex_poles[0]
            wn   = abs(p)               # frecuencia natural ωn
            zeta = -p.real / wn         # factor de amortiguamiento
            if zeta > 0:
                return 1 / (2 * zeta)   # Q = 1/(2ζ)
        # Estimación por BW para pasa-banda
        fc = [f for f in self.cutoff_freqs if f is not None]
        if len(fc) >= 2 and self.bandwidth and self.bandwidth > 0:
            f0 = np.sqrt(fc[0] * fc[-1])   # media geométrica = frecuencia central
            return f0 / self.bandwidth
        return None

    # ──────────────────────────────────────────────────────────────────────
    # GRAFICACIÓN DE BODE
    # ──────────────────────────────────────────────────────────────────────

    def plot_bode(self, fig_path, color='steelblue'):
        """
        Genera y guarda el diagrama de Bode completo (magnitud + fase).
        """
        fig = plt.figure(figsize=(11, 7))
        fig.patch.set_facecolor('#F8F9FA')
        gs  = gridspec.GridSpec(2, 1, hspace=0.45)

        # ── Diagrama de Magnitud ──────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor('#FFFFFF')
        ax1.semilogx(self.w / (2*np.pi), self.mag_dB, color=color, lw=2.2)
        ax1.set_xlabel('Frecuencia [Hz]', fontsize=10)
        ax1.set_ylabel('Magnitud [dB]',   fontsize=10)
        ax1.set_title(f'Diagrama de Bode — {self.name}', fontsize=12, fontweight='bold')
        ax1.grid(True, which='both', alpha=0.35)

        # Marcar frecuencias de corte
        max_dB = np.max(self.mag_dB)
        thresh  = max_dB - 3.0
        ax1.axhline(y=thresh, color='red', lw=1.2, ls='--', alpha=0.8,
                    label=f'−3 dB = {thresh:.1f} dB')
        fc_valid = [f for f in self.cutoff_freqs if f is not None]
        for i, fc in enumerate(fc_valid):
            ax1.axvline(x=fc, color='darkorange', lw=1.2, ls='--', alpha=0.9,
                        label=f'fc{i+1} = {fc:.2f} Hz')
        # Sombrear ancho de banda si hay dos fc
        if len(fc_valid) >= 2:
            ax1.axvspan(fc_valid[0], fc_valid[-1], alpha=0.08, color='green',
                        label=f'BW = {self.bandwidth:.2f} Hz')
        ax1.legend(fontsize=8, loc='lower left')
        # Anotación de pendiente dominante
        ax1.annotate('Pendiente: −20 dB/dec por polo\n+20 dB/dec por cero',
                     xy=(0.98, 0.97), xycoords='axes fraction',
                     ha='right', va='top', fontsize=7.5,
                     bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.7))

        # ── Diagrama de Fase ──────────────────────────────────────────────
        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor('#FFFFFF')
        ax2.semilogx(self.w / (2*np.pi), self.phase, color='tomato', lw=2.2)
        ax2.set_xlabel('Frecuencia [Hz]', fontsize=10)
        ax2.set_ylabel('Fase [°]',        fontsize=10)
        ax2.set_title(f'Diagrama de Fase — {self.name}', fontsize=12, fontweight='bold')
        ax2.grid(True, which='both', alpha=0.35)
        for fc in fc_valid:
            ax2.axvline(x=fc, color='darkorange', lw=1.2, ls='--', alpha=0.9)
        ax2.axhline(y=-45, color='purple', lw=1.0, ls=':', alpha=0.7, label='−45°/polo')
        ax2.axhline(y=-90, color='purple', lw=1.0, ls=':', alpha=0.7, label='−90° (1 polo)')
        ax2.legend(fontsize=8, loc='lower left')

        plt.tight_layout()
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    # ──────────────────────────────────────────────────────────────────────
    # REPORTE EN CONSOLA
    # ──────────────────────────────────────────────────────────────────────

    def report(self):
        """Imprime un reporte detallado del sistema."""
        sep = "─" * 62
        print(f"\n{sep}")
        print(f"  {self.name}")
        print(sep)

        # Función de transferencia
        print("  H(s) = N(s) / D(s)")
        print(f"  Num: {np.poly1d(self.num)}")
        print(f"  Den: {np.poly1d(self.den)}")

        # Polos y ceros
        print(f"\n  CEROS   : {[f'{z:.4f}' for z in self.zeros] or ['(ninguno)']}")
        print(f"  POLOS   : {[f'{p:.4f}' for p in self.poles]}")

        # Frecuencias
        fc_str = [f"{f:.4f} Hz" if f else "N/A" for f in self.cutoff_freqs]
        print(f"\n  Frec. de corte : {', '.join(fc_str)}")
        bw_str = f"{self.bandwidth:.4f} Hz" if self.bandwidth else "N/A"
        print(f"  Ancho de banda : {bw_str}")
        q_str  = f"{self.Q:.4f}" if self.Q else "N/A"
        print(f"  Factor Q       : {q_str}")
        print(sep)

    def summary_row(self):
        """Devuelve una fila para la tabla comparativa."""
        def fmt_complex(arr):
            parts = []
            for v in arr:
                if abs(v.imag) < 1e-6:
                    parts.append(f"{v.real:.2f}")
                else:
                    parts.append(f"{v.real:.2f}±{abs(v.imag):.2f}j")
            return ", ".join(parts) if parts else "—"

        fc_str = " | ".join(
            [f"{f:.2f} Hz" for f in self.cutoff_freqs if f is not None]
        ) or "—"
        bw_str = f"{self.bandwidth:.2f} Hz" if self.bandwidth else "—"
        q_str  = f"{self.Q:.3f}"            if self.Q          else "—"

        return {
            "Sistema"            : self.name,
            "Polos"              : fmt_complex(self.poles),
            "Ceros"              : fmt_complex(self.zeros),
            "Frec. de Corte"     : fc_str,
            "Ancho de Banda"     : bw_str,
            "Factor Q"           : q_str,
        }


# ──────────────────────────────────────────────────────────────────────────────
# DEFINICIÓN DE LOS 5 SISTEMAS
# ──────────────────────────────────────────────────────────────────────────────
#
# Cada sistema se define como:
#   H(s) = num / den   (coeficientes en potencias decrecientes de s)
#
# PARA CAMBIAR EL SISTEMA ANALIZADO:
#   Solo modifica num y den en la entrada correspondiente.
# ──────────────────────────────────────────────────────────────────────────────

def define_systems():
    systems_config = [

        # ─── S1: FILTRO PASA BAJAS de 1° orden ────────────────────────────
        # H(s) = ωc / (s + ωc)   con ωc = 2π·1000 rad/s (fc = 1 kHz)
        # Polo: s = -ωc = -6283.2 rad/s
        {
            "num"  : [6283.2],
            "den"  : [1, 6283.2],
            "name" : "S1: Filtro Pasa Bajas (1er orden, fc=1 kHz)",
            "color": "#1565C0"
        },

        # ─── S2: FILTRO PASA ALTAS de 1° orden ───────────────────────────
        # H(s) = s / (s + ωc)   con ωc = 2π·1000 rad/s
        # Polo: s = -6283.2 rad/s   |   Cero: s = 0
        {
            "num"  : [1, 0],
            "den"  : [1, 6283.2],
            "name" : "S2: Filtro Pasa Altas (1er orden, fc=1 kHz)",
            "color": "#2E7D32"
        },

        # ─── S3: FILTRO PASA BANDA de 2° orden ───────────────────────────
        # H(s) = (BW·s) / (s² + BW·s + ω0²)
        # ω0 = 2π·1000 rad/s,  BW = 2π·200 rad/s  → Q = ω0/BW = 5
        {
            "num"  : [1256.64, 0],
            "den"  : [1, 1256.64, 39478417.6],
            "name" : "S3: Filtro Pasa Banda (2° orden, f0=1 kHz, Q=5)",
            "color": "#6A1B9A"
        },

        # ─── S4: FILTRO NOTCH (RECHAZA BANDA) ────────────────────────────
        # H(s) = (s² + ω0²) / (s² + BW·s + ω0²)
        # ω0 = 2π·1000 rad/s,  BW = 2π·200 rad/s  → Q = 5
        # Ceros imaginarios puros: ±jω0  (atenuación infinita en f0)
        {
            "num"  : [1, 0, 39478417.6],
            "den"  : [1, 1256.64, 39478417.6],
            "name" : "S4: Filtro Notch (f0=1 kHz, Q=5)",
            "color": "#B71C1C"
        },

        # ─── S5: SISTEMA RESONANTE DE 2° ORDEN ───────────────────────────
        # H(s) = ωn² / (s² + 2ζωn·s + ωn²)
        # ωn = 2π·1000 rad/s,  ζ = 0.1  → Q = 1/(2ζ) = 5
        # Polos complejos conjugados con alta resonancia
        {
            "num"  : [39478417.6],
            "den"  : [1, 1256.64, 39478417.6],
            "name" : "S5: Sistema Resonante 2° Orden (ζ=0.1, Q=5)",
            "color": "#E65100"
        },
    ]
    return systems_config


# ──────────────────────────────────────────────────────────────────────────────
# EJECUCIÓN PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────

def main(output_dir="figures"):
    import os
    os.makedirs(output_dir, exist_ok=True)

    systems_config = define_systems()
    analyzers      = []
    fig_paths      = []

    print("\n" + "═"*62)
    print("  ANÁLISIS AUTOMATIZADO DE FUNCIONES DE TRANSFERENCIA")
    print("  Circuitos II — Analisis Por Python ")
    print("═"*62)

    for cfg in systems_config:
        analyzer = TransferFunctionAnalyzer(cfg["num"], cfg["den"], cfg["name"])
        analyzer.report()

        # Guardar diagrama de Bode
        fname = cfg["name"].split(":")[0].strip().replace(" ", "_") + "_bode.png"
        fpath = os.path.join(output_dir, fname)
        analyzer.plot_bode(fpath, color=cfg["color"])
        print(f"  ✓ Gráfica guardada: {fpath}")

        analyzers.append(analyzer)
        fig_paths.append(fpath)

    # ── Tabla comparativa ────────────────────────────────────────────────
    rows = [a.summary_row() for a in analyzers]
    if pd is not None:
        df = pd.DataFrame(rows)
        df.set_index("Sistema", inplace=True)

        print("\n" + "═"*62)
        print("  TABLA COMPARATIVA RESUMEN")
        print("═"*62)
        pd.set_option('display.max_colwidth', 40)
        pd.set_option('display.width', 120)
        print(df.to_string())
        print("═"*62 + "\n")

        # Guardar tabla CSV
        csv_path = os.path.join(output_dir, "tabla_comparativa.csv")
        df.to_csv(csv_path)
        print(f"  ✓ Tabla CSV guardada: {csv_path}")

        return analyzers, fig_paths, df
    else:
        print("\n" + "═"*62)
        print("  TABLA COMPARATIVA RESUMEN")
        print("═"*62)
        headers = ["Sistema", "Polos", "Ceros", "Frec. de Corte", "Ancho de Banda", "Factor Q"]
        widths = {h: max(len(h), *(len(str(row[h])) for row in rows)) for h in headers}
        print(" | ".join(h.ljust(widths[h]) for h in headers))
        print("-" * sum(widths[h] + 3 for h in headers[:-1]) + "-" + "-" * widths[headers[-1]])
        for row in rows:
            print(" | ".join(str(row[h]).ljust(widths[h]) for h in headers))
        print("═"*62 + "\n")
        print("  pandas no disponible: omitiendo tabla CSV.")

        return analyzers, fig_paths, None


if __name__ == "__main__":
    main(output_dir="figures")