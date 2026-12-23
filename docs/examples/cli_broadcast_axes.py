import giatools
if __name__ == '__main__':

    tool = giatools.ToolBaseplate()
    tool.add_input_image('mask', broadcast_axes='C')
    tool.add_input_image('image')
    tool.add_output_image('output')
    params = tool.parse_args().params
    for section in tool.run(params['joint_axes'])):
        section['output'] = section['image'].data * (
            section['mask'].data != 0
        )
    output = tool.processor.outputs['output']
    print(
        output.normalize_axes_like(output.original_axes)
    )
