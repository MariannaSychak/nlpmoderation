/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        discord: {
          bg: "#313338",
          sidebar: "#1e1f22",
          panel: "#2b2d31",
          text: "#f2f3f5",
          muted: "#b5bac1",
          accent: "#5865f2",
          clean: "#3ba55d",
          warn: "#faa81a",
          block: "#ed4245"
        }
      },
      boxShadow: {
        card: "0 10px 30px rgba(0,0,0,0.35)"
      }
    }
  },
  plugins: []
};

