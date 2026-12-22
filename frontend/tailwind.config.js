/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#040914',
          900: '#081124',
          800: '#0d1a35',
          700: '#13254a',
        },
      },
    },
  },
  plugins: [],
};
