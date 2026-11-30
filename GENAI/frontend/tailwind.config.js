/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        cream: {
          DEFAULT: '#F8F5F0',
          50: '#FDFCFA',
          100: '#F8F5F0',
          200: '#EDE8E0',
          300: '#DDD5C7',
        },
        ink: {
          DEFAULT: '#1A1F2E',
          50: '#F4F5F7',
          100: '#E8EAF0',
          200: '#C5CAD6',
          300: '#8E96AA',
          400: '#5A647A',
          500: '#3D4557',
          600: '#2D3444',
          700: '#1A1F2E',
          800: '#141720',
          900: '#0D0F16',
        },
        lime: {
          DEFAULT: '#8BC34A',
          50: '#F4F9EC',
          100: '#E4F3C8',
          200: '#C8E697',
          300: '#A8D563',
          400: '#8BC34A',
          500: '#6FAE2A',
          600: '#558A1F',
          700: '#3E6615',
        },
        violet: {
          DEFAULT: '#7C3AED',
          50: '#F5F0FF',
          100: '#EDE0FF',
          200: '#D8BFFF',
          300: '#B084FF',
          400: '#8B4CF7',
          500: '#7C3AED',
          600: '#6D28D9',
          700: '#5B21B6',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
}
