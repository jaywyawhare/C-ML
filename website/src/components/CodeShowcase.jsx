import { useState, useCallback } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { slideUp, useReveal } from '../hooks/useReveal'

const tabs = [
  { id: 'quick', label: 'Quick Start' },
  { id: 'python', label: 'Python' },
  { id: 'training', label: 'Training' },
  { id: 'dataset', label: 'Dataset Hub' },
  { id: 'gpu', label: 'GPU' },
]

const code = {
  quick: {
    plain: `#include "cml.h"

int main(void) {
    cml_init();

    // Build a simple model
    Sequential* model = cml_nn_sequential();
    DeviceType dev = cml_get_default_device();
    DType dt = cml_get_default_dtype();
    model = cml_nn_sequential_add(model, (Module*)cml_nn_linear(4, 16, dt, dev, true));
    model = cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    model = cml_nn_sequential_add(model, (Module*)cml_nn_linear(16, 3, dt, dev, true));

    // Forward pass
    Tensor* input = tensor_randn((int[]){1, 4}, 2, NULL);
    Tensor* output = cml_nn_module_forward((Module*)model, input);

    cml_cleanup();
    return 0;
}`,
    jsx: (
      <>
        <span className="pp">#include</span> <span className="str">"cml.h"</span>{'\n\n'}
        <span className="type">int</span> <span className="fn">main</span>(<span className="type">void</span>) {'{\n'}
        {'    '}<span className="fn">cml_init</span>();{'\n\n'}
        {'    '}<span className="cm">// Build a simple model</span>{'\n'}
        {'    '}<span className="type">Sequential</span>* model = <span className="fn">cml_nn_sequential</span>();{'\n'}
        {'    '}<span className="type">DeviceType</span> dev = <span className="fn">cml_get_default_device</span>();{'\n'}
        {'    '}<span className="type">DType</span> dt = <span className="fn">cml_get_default_dtype</span>();{'\n'}
        {'    '}model = <span className="fn">cml_nn_sequential_add</span>(model, (<span className="type">Module</span>*)<span className="fn">cml_nn_linear</span>(<span className="num">4</span>, <span className="num">16</span>, dt, dev, <span className="kw">true</span>));{'\n'}
        {'    '}model = <span className="fn">cml_nn_sequential_add</span>(model, (<span className="type">Module</span>*)<span className="fn">cml_nn_relu</span>(<span className="kw">false</span>));{'\n'}
        {'    '}model = <span className="fn">cml_nn_sequential_add</span>(model, (<span className="type">Module</span>*)<span className="fn">cml_nn_linear</span>(<span className="num">16</span>, <span className="num">3</span>, dt, dev, <span className="kw">true</span>));{'\n\n'}
        {'    '}<span className="cm">// Forward pass</span>{'\n'}
        {'    '}<span className="type">Tensor</span>* input = <span className="fn">tensor_randn</span>((<span className="type">int</span>[]){'{'}
        <span className="num">1</span>, <span className="num">4</span>{'}'}, <span className="num">2</span>, <span className="kw">NULL</span>);{'\n'}
        {'    '}<span className="type">Tensor</span>* output = <span className="fn">cml_nn_module_forward</span>((<span className="type">Module</span>*)model, input);{'\n\n'}
        {'    '}<span className="fn">cml_cleanup</span>();{'\n'}
        {'    '}<span className="kw">return</span> <span className="num">0</span>;{'\n'}
        {'}'}
      </>
    ),
  },
  python: {
    plain: `import cml
import numpy as np

cml.init()

# NumPy in, PyTorch-style API out -- all off the top-level cml.* namespace
X = cml.Tensor.from_numpy(np.random.randn(64, 4).astype("float32"))
y = cml.Tensor.from_numpy(np.random.randint(0, 3, 64))  # 1-D class indices

model = cml.Sequential()
model.add(cml.Linear(4, 16))
model.add(cml.ReLU())
model.add(cml.Linear(16, 3))

# Train with Adam
opt = cml.Adam(model, lr=0.01)
for epoch in range(100):
    opt.zero_grad()
    loss = cml.cross_entropy_loss(model(X), y)
    loss.backward()
    opt.step()

cml.cleanup()`,
    jsx: (
      <>
        <span className="kw">import</span> cml{'\n'}
        <span className="kw">import</span> numpy <span className="kw">as</span> np{'\n\n'}
        cml.<span className="fn">init</span>(){'\n\n'}
        <span className="cm"># NumPy in, PyTorch-style API out -- all off the top-level cml.* namespace</span>{'\n'}
        X = cml.<span className="type">Tensor</span>.<span className="fn">from_numpy</span>(np.random.<span className="fn">randn</span>(<span className="num">64</span>, <span className="num">4</span>).<span className="fn">astype</span>(<span className="str">"float32"</span>)){'\n'}
        y = cml.<span className="type">Tensor</span>.<span className="fn">from_numpy</span>(np.random.<span className="fn">randint</span>(<span className="num">0</span>, <span className="num">3</span>, <span className="num">64</span>)){'  '}<span className="cm"># 1-D class indices</span>{'\n\n'}
        model = cml.<span className="fn">Sequential</span>(){'\n'}
        model.<span className="fn">add</span>(cml.<span className="fn">Linear</span>(<span className="num">4</span>, <span className="num">16</span>)){'\n'}
        model.<span className="fn">add</span>(cml.<span className="fn">ReLU</span>()){'\n'}
        model.<span className="fn">add</span>(cml.<span className="fn">Linear</span>(<span className="num">16</span>, <span className="num">3</span>)){'\n\n'}
        <span className="cm"># Train with Adam</span>{'\n'}
        opt = cml.<span className="fn">Adam</span>(model, lr=<span className="num">0.01</span>){'\n'}
        <span className="kw">for</span> epoch <span className="kw">in</span> <span className="fn">range</span>(<span className="num">100</span>):{'\n'}
        {'    '}opt.<span className="fn">zero_grad</span>(){'\n'}
        {'    '}loss = cml.<span className="fn">cross_entropy_loss</span>(<span className="fn">model</span>(X), y){'\n'}
        {'    '}loss.<span className="fn">backward</span>(){'\n'}
        {'    '}opt.<span className="fn">step</span>(){'\n\n'}
        cml.<span className="fn">cleanup</span>()
      </>
    ),
  },
  training: {
    plain: `#include "cml.h"

// Load dataset and build model
Dataset* ds = cml_dataset_load("iris");
dataset_normalize(ds, "minmax");
Dataset *train, *test;
dataset_split(ds, 0.8f, &train, &test);
Tensor* labels = tensor_reshape(train->y, &train->num_samples, 1);  // 1-D class indices

DeviceType dev = cml_get_default_device();
DType dt = cml_get_default_dtype();
Sequential* model = cml_nn_sequential();
model = cml_nn_sequential_add(model, (Module*)cml_nn_linear(4, 16, dt, dev, true));
model = cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
model = cml_nn_sequential_add(model, (Module*)cml_nn_linear(16, 3, dt, dev, true));

// Train with Adam optimizer
Optimizer* opt = cml_optim_adam_for_model((Module*)model, 0.01f, 0.0f, 0.9f, 0.999f, 1e-8f);
for (int epoch = 0; epoch < 100; epoch++) {
    cml_optim_zero_grad(opt);
    Tensor* out = cml_nn_module_forward((Module*)model, train->X);
    Tensor* loss = cml_nn_cross_entropy_loss(out, labels);
    cml_backward(loss, NULL, false, false);
    cml_optim_step(opt);
}`,
    jsx: (
      <>
        <span className="pp">#include</span> <span className="str">"cml.h"</span>{'\n\n'}
        <span className="cm">// Load dataset and build model</span>{'\n'}
        <span className="type">Dataset</span>* ds = <span className="fn">cml_dataset_load</span>(<span className="str">"iris"</span>);{'\n'}
        <span className="fn">dataset_normalize</span>(ds, <span className="str">"minmax"</span>);{'\n'}
        <span className="type">Dataset</span> *train, *test;{'\n'}
        <span className="fn">dataset_split</span>(ds, <span className="num">0.8f</span>, &train, &test);{'\n'}
        <span className="type">Tensor</span>* labels = <span className="fn">tensor_reshape</span>(train{'->'}y, &train{'->'}num_samples, <span className="num">1</span>);{'  '}<span className="cm">// 1-D class indices</span>{'\n\n'}
        <span className="type">DeviceType</span> dev = <span className="fn">cml_get_default_device</span>();{'\n'}
        <span className="type">DType</span> dt = <span className="fn">cml_get_default_dtype</span>();{'\n'}
        <span className="type">Sequential</span>* model = <span className="fn">cml_nn_sequential</span>();{'\n'}
        model = <span className="fn">cml_nn_sequential_add</span>(model, (<span className="type">Module</span>*)<span className="fn">cml_nn_linear</span>(<span className="num">4</span>, <span className="num">16</span>, dt, dev, <span className="kw">true</span>));{'\n'}
        model = <span className="fn">cml_nn_sequential_add</span>(model, (<span className="type">Module</span>*)<span className="fn">cml_nn_relu</span>(<span className="kw">false</span>));{'\n'}
        model = <span className="fn">cml_nn_sequential_add</span>(model, (<span className="type">Module</span>*)<span className="fn">cml_nn_linear</span>(<span className="num">16</span>, <span className="num">3</span>, dt, dev, <span className="kw">true</span>));{'\n\n'}
        <span className="cm">// Train with Adam optimizer</span>{'\n'}
        <span className="type">Optimizer</span>* opt = <span className="fn">cml_optim_adam_for_model</span>((<span className="type">Module</span>*)model, <span className="num">0.01f</span>, <span className="num">0.0f</span>, <span className="num">0.9f</span>, <span className="num">0.999f</span>, <span className="num">1e-8f</span>);{'\n'}
        <span className="kw">for</span> (<span className="type">int</span> epoch = <span className="num">0</span>; epoch {'<'} <span className="num">100</span>; epoch++) {'{\n'}
        {'    '}<span className="fn">cml_optim_zero_grad</span>(opt);{'\n'}
        {'    '}<span className="type">Tensor</span>* out = <span className="fn">cml_nn_module_forward</span>((<span className="type">Module</span>*)model, train{'->'}X);{'\n'}
        {'    '}<span className="type">Tensor</span>* loss = <span className="fn">cml_nn_cross_entropy_loss</span>(out, labels);{'\n'}
        {'    '}<span className="fn">cml_backward</span>(loss, <span className="kw">NULL</span>, <span className="kw">false</span>, <span className="kw">false</span>);{'\n'}
        {'    '}<span className="fn">cml_optim_step</span>(opt);{'\n'}
        {'}'}
      </>
    ),
  },
  dataset: {
    plain: `#include "cml.h"

// One-liner dataset loading with auto-download and caching
Dataset* iris     = cml_dataset_load("iris");       // 150 samples, 4 features
Dataset* mnist    = cml_dataset_load("mnist");      // 70k samples, 784 features
Dataset* cifar    = cml_dataset_load("cifar10");    // 60k samples, 3072 features
Dataset* custom   = cml_dataset_from_csv("data.csv", -1);  // Custom CSV

// Built-in preprocessing
dataset_normalize(iris, "minmax");
dataset_shuffle(iris, 42);

Dataset *train, *test;
dataset_split(iris, 0.8f, &train, &test);

// Available: iris, wine, breast_cancer, boston, mnist,
//            fashion_mnist, cifar10, airline, digits`,
    jsx: (
      <>
        <span className="pp">#include</span> <span className="str">"cml.h"</span>{'\n\n'}
        <span className="cm">// One-liner dataset loading with auto-download and caching</span>{'\n'}
        <span className="type">Dataset</span>* iris{'     '}= <span className="fn">cml_dataset_load</span>(<span className="str">"iris"</span>);{'       '}<span className="cm">// 150 samples, 4 features</span>{'\n'}
        <span className="type">Dataset</span>* mnist{'    '}= <span className="fn">cml_dataset_load</span>(<span className="str">"mnist"</span>);{'      '}<span className="cm">// 70k samples, 784 features</span>{'\n'}
        <span className="type">Dataset</span>* cifar{'    '}= <span className="fn">cml_dataset_load</span>(<span className="str">"cifar10"</span>);{'    '}<span className="cm">// 60k samples, 3072 features</span>{'\n'}
        <span className="type">Dataset</span>* custom{'   '}= <span className="fn">cml_dataset_from_csv</span>(<span className="str">"data.csv"</span>, <span className="num">-1</span>);{'  '}<span className="cm">// Custom CSV</span>{'\n\n'}
        <span className="cm">// Built-in preprocessing</span>{'\n'}
        <span className="fn">dataset_normalize</span>(iris, <span className="str">"minmax"</span>);{'\n'}
        <span className="fn">dataset_shuffle</span>(iris, <span className="num">42</span>);{'\n\n'}
        <span className="type">Dataset</span> *train, *test;{'\n'}
        <span className="fn">dataset_split</span>(iris, <span className="num">0.8f</span>, &train, &test);{'\n\n'}
        <span className="cm">// Available: iris, wine, breast_cancer, boston, mnist,</span>{'\n'}
        <span className="cm">//            fashion_mnist, cifar10, airline, digits</span>
      </>
    ),
  },
  gpu: {
    plain: `#include "cml.h"

// Automatic GPU dispatch: CUDA -> ROCm -> OpenCL -> Metal -> Vulkan -> WebGPU -> CPU
DeviceType dev = device_get_best_available();  // Auto-detects best backend

// Create tensors on GPU
TensorConfig cfg = {.device = dev, .has_device = true};
Tensor* a = tensor_randn((int[]){1024, 1024}, 2, &cfg);
Tensor* b = tensor_randn((int[]){1024, 1024}, 2, &cfg);

// Operations automatically dispatched to GPU
Tensor* c = tensor_matmul(a, b);
tensor_ensure_executed(c);

// IR graph optimization with kernel fusion
CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
cml_ir_enable_auto_capture(graph);
Tensor* d = tensor_relu(tensor_add(c, a));
cml_ir_disable_auto_capture();
cml_ir_optimize(graph);  // Fuses ops, eliminates redundancy
cml_ir_execute(graph);`,
    jsx: (
      <>
        <span className="pp">#include</span> <span className="str">"cml.h"</span>{'\n\n'}
        <span className="cm">{'// Automatic GPU dispatch: CUDA -> ROCm -> OpenCL -> Metal -> Vulkan -> WebGPU -> CPU'}</span>{'\n'}
        <span className="type">DeviceType</span> dev = <span className="fn">device_get_best_available</span>();{'  '}<span className="cm">{'// Auto-detects best backend'}</span>{'\n\n'}
        <span className="cm">// Create tensors on GPU</span>{'\n'}
        <span className="type">TensorConfig</span> cfg = {'{'}.device = dev, .has_device = <span className="kw">true</span>{'}'};{'\n'}
        <span className="type">Tensor</span>* a = <span className="fn">tensor_randn</span>((<span className="type">int</span>[]){'{'}
        <span className="num">1024</span>, <span className="num">1024</span>{'}'}, <span className="num">2</span>, &cfg);{'\n'}
        <span className="type">Tensor</span>* b = <span className="fn">tensor_randn</span>((<span className="type">int</span>[]){'{'}
        <span className="num">1024</span>, <span className="num">1024</span>{'}'}, <span className="num">2</span>, &cfg);{'\n\n'}
        <span className="cm">// Operations automatically dispatched to GPU</span>{'\n'}
        <span className="type">Tensor</span>* c = <span className="fn">tensor_matmul</span>(a, b);{'\n'}
        <span className="fn">tensor_ensure_executed</span>(c);{'\n\n'}
        <span className="cm">// IR graph optimization with kernel fusion</span>{'\n'}
        <span className="type">CMLGraph_t</span> graph = <span className="fn">cml_ir_new</span>(IR_TARGET_C);{'\n'}
        <span className="fn">cml_ir_enable_auto_capture</span>(graph);{'\n'}
        <span className="type">Tensor</span>* d = <span className="fn">tensor_relu</span>(<span className="fn">tensor_add</span>(c, a));{'\n'}
        <span className="fn">cml_ir_disable_auto_capture</span>();{'\n'}
        <span className="fn">cml_ir_optimize</span>(graph);{'  '}<span className="cm">// Fuses ops, eliminates redundancy</span>{'\n'}
        <span className="fn">cml_ir_execute</span>(graph);
      </>
    ),
  },
}

export default function CodeShowcase() {
  const [tab, setTab] = useState('quick')
  const [copyLabel, setCopyLabel] = useState('copy')
  const ref = useReveal(el => slideUp(el, 30, el, 'top 80%', { duration: 0.6 }))

  const onCopy = useCallback(() => {
    navigator.clipboard.writeText(code[tab].plain)
    setCopyLabel('copied')
    setTimeout(() => setCopyLabel('copy'), 1200)
  }, [tab])

  return (
    <section id="code" ref={ref} style={{ opacity: 0 }}>
      <div className="section-center" style={{ marginBottom: 48 }}>
        <div className="section-label">Developer experience</div>
        <h2 className="section-heading">10 lines to first training loop.</h2>
        <p className="section-sub center">Simple C API. Full control when you need it.</p>
      </div>

      <div className="code-wrap">
        <div className="code-tabs">
          {tabs.map(t => (
            <button
              key={t.id}
              className={`code-tab ${tab === t.id ? 'active' : ''}`}
              onClick={() => { setTab(t.id); setCopyLabel('copy') }}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div className="code-body">
          <button className="code-copy" onClick={onCopy}>{copyLabel}</button>
          <AnimatePresence mode="wait">
            <motion.pre
              key={tab}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.15 }}
            >
              {code[tab].jsx}
            </motion.pre>
          </AnimatePresence>
        </div>
      </div>
    </section>
  )
}
