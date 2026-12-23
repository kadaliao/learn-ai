import { createRoot } from 'react-dom/client'
import '@fontsource/spectral/400.css'
import '@fontsource/spectral/400-italic.css'
import '@chinese-fonts/zqfs/dist/ZhuqueFangsong-Regular/result.css'
import '@fontsource-variable/noto-sans-sc/index.css'
import 'katex/dist/katex.min.css'
import './styles/base.css'
import { App } from './App'
createRoot(document.getElementById('root')!).render(<App />)
