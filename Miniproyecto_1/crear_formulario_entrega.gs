/**
 * Crea en Google Forms el formulario de entrega del Miniproyecto 1.
 *
 * Uso:
 *   1. Abrir https://script.google.com con la cuenta que será dueña del formulario
 *      y crear un proyecto nuevo.
 *   2. Pegar este archivo completo en Código.gs, revisar CONFIG y guardar.
 *   3. Elegir la función crearFormulario y pulsar Ejecutar; autorizar los permisos.
 *   4. En el registro de ejecución aparecen los enlaces del formulario.
 *   5. Agregar a mano la pregunta de carga de archivo (Apps Script no puede crearla);
 *      los pasos se imprimen en el registro.
 */
const CONFIG = {
  titulo: 'Miniproyecto 1: entrega del notebook',
  descripcion:
    'Aprendizaje No Supervisado — Maestría en Inteligencia Artificial, FMAT.\n' +
    'Miniproyecto 1: comparación de algoritmos de agrupamiento con el conjunto Seeds.\n\n' +
    'Sube tu notebook ejecutado, con las salidas visibles, con el nombre ' +
    'MP1_Apellido_Nombre.ipynb. Puedes editar tu respuesta para reemplazar el archivo ' +
    'mientras el formulario esté abierto.',
  // Dominio del correo institucional de los estudiantes (sin @). Revisar antes de ejecutar.
  dominio: 'alumnos.uady.mx',
};

function crearFormulario() {
  const form = FormApp.create(CONFIG.titulo);
  form.setDescription(CONFIG.descripcion)
      .setCollectEmail(false)            // el correo institucional se pide como pregunta
      .setAllowResponseEdits(true)       // permite reemplazar el notebook
      .setLimitOneResponsePerUser(true)  // una respuesta por cuenta de Google
      .setProgressBar(false)
      .setConfirmationMessage('Recibimos tu entrega del Miniproyecto 1. Gracias.');

  form.addTextItem()
      .setTitle('Nombre completo')
      .setHelpText('Apellidos y nombre(s).')
      .setRequired(true);

  const dominio = CONFIG.dominio.replace(/\./g, '\\.');
  const validacion = FormApp.createTextValidation()
      .requireTextMatchesPattern('^[A-Za-z0-9._%+-]+@' + dominio + '$')
      .setHelpText('Usa tu correo institucional (@' + CONFIG.dominio + ').')
      .build();
  form.addTextItem()
      .setTitle('Correo institucional')
      .setRequired(true)
      .setValidation(validacion);

  // Hoja de cálculo con las respuestas, junto al formulario en Drive.
  const hoja = SpreadsheetApp.create(CONFIG.titulo + ' (respuestas)');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, hoja.getId());

  Logger.log('Editar el formulario: ' + form.getEditUrl());
  Logger.log('Enlace para los estudiantes: ' + form.getPublishedUrl());
  Logger.log('Hoja de respuestas: ' + hoja.getUrl());
  Logger.log(
      'Falta un paso manual. En el editor del formulario: Agregar pregunta > Subir archivo.\n' +
      '  Título: Notebook ejecutado (MP1_Apellido_Nombre.ipynb); Obligatoria.\n' +
      '  Dejar DESACTIVADO "Permitir solo tipos de archivo específicos" (.ipynb no está en la lista).\n' +
      '  Número máximo de archivos: 1. Tamaño máximo: 10 MB.');
}
