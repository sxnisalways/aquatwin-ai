import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "AquaTwin AI",
    short_name: "AquaTwin AI",
    description:
      "Physics-Informed Wastewater Digital Twin — Activated Sludge Sizing, Thai Law B.E. 2560 Checker, IWA BSM2 Soft-Sensor, Exact TreeSHAP & AI Aeration Optimizer.",
    start_url: "/",
    display: "standalone",
    background_color: "#0B192C",
    theme_color: "#0B192C",
    icons: [
      {
        src: "/icons/icon-192.png",
        sizes: "192x192",
        type: "image/png",
      },
      {
        src: "/icons/icon-512.png",
        sizes: "512x512",
        type: "image/png",
      },
    ],
  };
}
