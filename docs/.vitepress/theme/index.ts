import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import ModuleGrid from './components/ModuleGrid.vue'
import 'katex/dist/katex.min.css'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('ModuleGrid', ModuleGrid)
  }
} satisfies Theme
