import giatools
if __name__ == '__main__':

    tool = giatools.ToolBaseplate(params_required=False)
    tool.add_input_image('mask', broadcast_axes='C')
    tool.add_input_image('image')
    tool.add_output_image('output')
    for section in tool.run('YX'):
        section['output'] = section['image'].data * (
            section['mask'].data != 0
        )
    print(tool.processor.outputs['output'].axes)
    print(tool.processor.outputs['output'].shape)
